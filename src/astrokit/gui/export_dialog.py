"""The dialog for saving the image on screen in another format: name, format, bit depth, what to write, and where."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from astrokit import export
from astrokit import settings as app_settings
from astrokit.export import DEPTH_LABELS, DEPTHS, FORMAT_LABELS, FORMATS, SUFFIXES, ExportSettings

SETTINGS_KEY = "export"
SOURCE_LABELS = {"stretched": "화면에 보이는 모습 (현재 스트레치 적용)", "linear": "원본 데이터 (선형, 스트레치 없음)"}
BAD_NAME_CHARACTERS = '\\/:*?"<>|'  # cannot be in a file name on Windows


def _format_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return ""


class ExportDialog(QDialog):
    """Asks how, under which name and where to save `data`; `settings()` and `path()` are valid after `exec()` returns accepted.

    One image: `name_edit` is the file name (the extension follows the format), `path_edit` the folder.
    Several images: `name_edit` is a text added to the end of every file's own name (empty: names stay as they are).
    """

    def __init__(self, parent: QWidget | None, data: np.ndarray, name: str, folder: str, flip: bool = True,
                 names: list[str] | None = None):
        """`names` (the file names without extension) switches to saving several images into one folder."""
        super().__init__(parent)
        self._names = list(names) if names and len(names) > 1 else []
        self._batch = bool(self._names)
        self.setWindowTitle("다른 형식으로 저장")
        self.setMinimumWidth(520)
        self._data = data
        self._flip = flip
        planes = data.shape[0] if data.ndim == 3 else 1
        low, high, missing = export.range_report(data)
        self._range = (low, high)
        head = f"이미지 {len(self._names)}개를 같은 설정으로 저장합니다 (아래는 첫 번째 이미지 기준)\n" if self._batch else ""
        self.info = QLabel(
            head + f"{data.shape[-1]} × {data.shape[-2]} 픽셀, {'RGB 컬러' if planes == 3 else '모노'}, 원본 {data.dtype}\n"
            f"값의 범위 {low:.6g} ~ {high:.6g}" + ("  (데이터 없는 픽셀 있음)" if missing else ""))
        remembered = app_settings.load().get(SETTINGS_KEY) or {}

        self.format_box = QComboBox()
        for fmt in FORMATS:
            self.format_box.addItem(FORMAT_LABELS[fmt], fmt)
        self.depth_box = QComboBox()
        self.source_box = QComboBox()
        for key, label in SOURCE_LABELS.items():
            self.source_box.addItem(label, key)
        self.scaling_box = QComboBox()
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(int(remembered.get("jpeg_quality", 95)))
        self.name_edit = QLineEdit()
        self.extension_label = QLabel()
        self.path_edit = QLineEdit()  # the folder
        self.browse_button = QPushButton("찾아보기…")
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #e0a050;")
        self.size_label = QLabel()

        name_row = QHBoxLayout()
        name_row.addWidget(self.name_edit, 1)
        name_row.addWidget(self.extension_label)
        path_row = QHBoxLayout()
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.browse_button)
        form = QFormLayout()
        form.addRow("이름 뒤에 덧붙일 글" if self._batch else "파일 이름", name_row)
        form.addRow("형식", self.format_box)
        form.addRow("비트 수", self.depth_box)
        form.addRow("저장할 내용", self.source_box)
        self.scaling_label = QLabel("값 범위")
        form.addRow(self.scaling_label, self.scaling_box)
        self.quality_label = QLabel("JPEG 화질")
        form.addRow(self.quality_label, self.quality_spin)
        form.addRow("저장 폴더", path_row)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("저장")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addLayout(form)
        layout.addWidget(self.size_label)
        layout.addWidget(self.warning)
        layout.addWidget(self.buttons)

        self.format_box.setCurrentIndex(max(0, self.format_box.findData(remembered.get("format", "png"))))
        self._fill_depths(remembered.get("depth"))
        self.source_box.setCurrentIndex(max(0, self.source_box.findData(remembered.get("source", "stretched"))))
        self._fill_scalings(remembered.get("scaling"))
        self.path_edit.setText(folder)
        if self._batch:
            self.name_edit.setPlaceholderText("예: _8bit  (비워 두면 원래 이름 그대로)")
        else:
            self.name_edit.setText(name)
            self.name_edit.selectAll()
        self._show_extension()
        self.format_box.currentIndexChanged.connect(self._on_format)
        self.depth_box.currentIndexChanged.connect(self._on_depth)
        self.source_box.currentIndexChanged.connect(self._on_source)
        self.scaling_box.currentIndexChanged.connect(self._refresh)
        self.browse_button.clicked.connect(self._browse)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        self._refresh()

    # -- the choices --------------------------------------------------------------------------------------

    def _fill_depths(self, preferred: str | None = None) -> None:
        fmt = self.format_box.currentData()
        wanted = export.default_depth(fmt, preferred or self.depth_box.currentData())
        self.depth_box.blockSignals(True)
        self.depth_box.clear()
        for depth in DEPTHS[fmt]:
            self.depth_box.addItem(DEPTH_LABELS[depth], depth)
        self.depth_box.setCurrentIndex(self.depth_box.findData(wanted))
        self.depth_box.blockSignals(False)

    def _fill_scalings(self, preferred: str | None = None) -> None:
        """What 'keep' and 'normalize' mean depends on the number type; the choices are named for it."""
        keep = preferred or self.scaling_box.currentData() or "keep"
        floating = self.depth_box.currentData() == "float32"
        self.scaling_box.blockSignals(True)
        self.scaling_box.clear()
        self.scaling_box.addItem("값 그대로" if floating else "값 그대로 (범위를 벗어나면 잘림)", "keep")
        self.scaling_box.addItem("0~1로 맞춤 (최솟값~최댓값)" if floating else "전체 범위로 맞춤 (최솟값~최댓값)", "normalize")
        self.scaling_box.setCurrentIndex(max(0, self.scaling_box.findData(keep)))
        self.scaling_box.blockSignals(False)

    def _on_format(self) -> None:
        self._fill_depths()
        self._fill_scalings()
        self._show_extension()
        self._refresh()

    def _on_depth(self) -> None:
        self._fill_scalings()  # the wording of the two range choices depends on the number type
        self._refresh()

    def _on_source(self) -> None:
        self._refresh()

    def settings(self) -> ExportSettings:
        return ExportSettings(
            format=self.format_box.currentData(), depth=self.depth_box.currentData(),
            source=self.source_box.currentData(), scaling=self.scaling_box.currentData(),
            jpeg_quality=self.quality_spin.value(), flip=self._flip)

    def _stem(self) -> str:
        """The typed file name without a format extension (a '.png' typed by hand is not doubled)."""
        text = self.name_edit.text().strip()
        known = {s for suffixes in export._ACCEPTED_SUFFIXES.values() for s in suffixes}
        return text[: -len(Path(text).suffix)] if Path(text).suffix.lower() in known else text

    def path(self) -> Path:
        """The file to write, or (for several images) the folder to write them in."""
        folder = Path(self.path_edit.text().strip())
        if self._batch:
            return folder
        return export.with_suffix(folder / self._stem(), self.format_box.currentData())

    def stems(self) -> list[str]:
        """The names (without extension) of the files written for several images: each own name plus the typed text."""
        return [name + self.name_edit.text().strip() for name in self._names]

    def _show_extension(self) -> None:
        self.extension_label.setText(export.SUFFIXES[self.format_box.currentData()])

    def _refresh(self) -> None:
        settings = self.settings()
        linear = settings.source == "linear"
        for widget in (self.scaling_label, self.scaling_box):
            widget.setVisible(linear)
        jpeg = settings.format == "jpeg"
        for widget in (self.quality_label, self.quality_spin):
            widget.setVisible(jpeg)
        bytes_per = {"uint8": 1, "uint16": 2, "float32": 4}[settings.depth]
        count = int(np.prod(self._data.shape))
        raw = count * bytes_per
        compressed = "" if settings.format in ("fits", "tiff") else " (압축되어 더 작아집니다)"
        self.size_label.setText(f"압축 전 크기 약 {_format_size(raw)}{compressed}")
        messages = []
        clipping = export.estimate_clipping(self._data, settings)
        if clipping > 0:
            low, high = self._range
            share = f"{100 * clipping:.1f}%" if clipping >= 0.001 else "0.1% 미만"
            messages.append(f"⚠ 값의 약 {share}가 {DEPTH_LABELS[settings.depth]} 범위(0~{int(export._MAXIMUM[settings.depth])})를 벗어나 잘립니다 "
                            f"(데이터 범위 {low:.6g} ~ {high:.6g}). '전체 범위로 맞춤'을 쓰면 잘리지 않습니다")
        if linear and settings.format in ("png", "jpeg"):
            messages.append("선형 데이터는 어두워 보입니다. 공유용 사진이면 '화면에 보이는 모습'을 고르세요")
        if settings.source == "stretched" and settings.format in ("fits", "tiff") and settings.depth == "float32":
            messages.append("스트레치가 적용된 값이라 선형 데이터가 아닙니다 (이후 보정에는 '원본 데이터'를 쓰세요)")
        self.warning.setText("\n".join(messages))
        self.warning.setVisible(bool(messages))

    # -- the file -----------------------------------------------------------------------------------------

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "저장할 폴더", self.path_edit.text().strip() or app_settings.start_folder())
        if folder:
            self.path_edit.setText(folder)

    def _accept(self) -> None:
        folder_text = self.path_edit.text().strip()
        text = self.name_edit.text().strip()
        if not self._batch and not self._stem():
            QMessageBox.warning(self, "저장할 수 없음", "저장할 파일 이름을 입력하세요.")
            return
        if any(ch in text for ch in BAD_NAME_CHARACTERS):
            QMessageBox.warning(self, "저장할 수 없음", f"파일 이름에는 {' '.join(BAD_NAME_CHARACTERS)} 문자를 쓸 수 없습니다.")
            return
        if not folder_text:
            QMessageBox.warning(self, "저장할 수 없음", "저장할 폴더를 입력하세요.")
            return
        folder = Path(folder_text)
        if folder.exists() and not folder.is_dir():
            QMessageBox.warning(self, "저장할 수 없음", "폴더 이름이 이미 다른 파일로 있습니다.")
            return
        suffix = export.SUFFIXES[self.format_box.currentData()]
        if self._batch:
            stems = self.stems()
            if len(set(stems)) != len(stems):
                QMessageBox.warning(self, "저장할 수 없음", "같은 이름이 여러 개 생깁니다. 덧붙일 글을 확인하세요.")
                return
            existing = [n + suffix for n in stems if (folder / (n + suffix)).exists()]
            if existing and QMessageBox.question(
                    self, "덮어쓰기", existing[0] + (f" 외 {len(existing) - 1}개 파일" if len(existing) > 1 else "")
                    + "이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
                return
            self._remember()
            self.accept()
            return
        target = self.path()
        if target.is_dir():
            QMessageBox.warning(self, "저장할 수 없음", "같은 이름의 폴더가 이미 있습니다. 다른 이름을 입력하세요.")
            return
        if target.exists() and QMessageBox.question(self, "덮어쓰기", f"{target.name}이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
            return
        self._remember()
        self.accept()

    def _remember(self) -> None:
        values = app_settings.load()
        settings = self.settings()
        values[SETTINGS_KEY] = {"format": settings.format, "depth": settings.depth, "source": settings.source,
                                "scaling": settings.scaling, "jpeg_quality": settings.jpeg_quality}
        app_settings.save(values)
