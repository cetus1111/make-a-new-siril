"""Saving the image that is on screen as FITS, PNG, TIFF or JPEG, in several bit depths (no Qt).

Two questions decide what ends up in the file:

- Which data? `source="stretched"` writes the picture as it looks on screen (the stretch of the viewer applied), which is
  what a PNG or JPEG for sharing needs. `source="linear"` writes the real measured values, which is what further
  processing needs.
- How are the values put into the chosen number type? Floating-point files (32-bit) take them as they are. Integer files
  (8 or 16 bit) either keep the values and clip what does not fit (`scaling="keep"`: right for data that already lies
  within 0..255 or 0..65535, such as camera ADU) or stretch the lowest-to-highest range over the whole number range
  (`scaling="normalize"`). A stretched picture is already between 0 and 1 and simply fills the range.

Pictures (PNG, TIFF, JPEG) are written in screen orientation, top row first, so they look like the viewer; FITS keeps the
array order of the data, and its header. Colour data is RGB in all of them. Files are written through memory buffers,
so folder and file names in any language work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

FORMATS = ("fits", "png", "tiff", "jpeg")
FORMAT_LABELS = {"fits": "FITS", "png": "PNG", "tiff": "TIFF", "jpeg": "JPEG"}
SUFFIXES = {"fits": ".fits", "png": ".png", "tiff": ".tif", "jpeg": ".jpg"}
_ACCEPTED_SUFFIXES = {"fits": (".fits", ".fit", ".fts"), "png": (".png",), "tiff": (".tif", ".tiff"), "jpeg": (".jpg", ".jpeg")}
DEPTHS = {"fits": ("uint8", "uint16", "float32"), "png": ("uint8", "uint16"), "tiff": ("uint8", "uint16", "float32"), "jpeg": ("uint8",)}
DEPTH_LABELS = {"uint8": "8비트 정수", "uint16": "16비트 정수", "float32": "32비트 실수"}
SOURCES = ("stretched", "linear")
SCALINGS = ("keep", "normalize")
_MAXIMUM = {"uint8": 255.0, "uint16": 65535.0}


@dataclass
class ExportSettings:
    format: str = "png"
    depth: str = "uint8"
    source: str = "stretched"  # "stretched" (as on screen) or "linear" (the data itself)
    scaling: str = "keep"  # linear data into an integer or float file: "keep" the values or "normalize" the range
    jpeg_quality: int = 95
    flip: bool = True  # pictures only: write the rows in screen order (FITS data is stored bottom row first)

    def validate(self) -> None:
        if self.format not in FORMATS:
            raise ValueError(f"format must be one of {FORMATS}")
        if self.depth not in DEPTHS[self.format]:
            raise ValueError(f"{FORMAT_LABELS[self.format]} cannot be written as {self.depth}; choose from {DEPTHS[self.format]}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if self.scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")


@dataclass
class ExportReport:
    path: Path
    size: int  # bytes written
    shape: tuple
    clipped: int  # finite values that did not fit the number range and were cut
    nan: int  # missing pixels (written as 0 where the file cannot hold them)
    total: int  # values written, for the fractions
    notes: list[str] = field(default_factory=list)

    @property
    def clipped_fraction(self) -> float:
        return self.clipped / self.total if self.total else 0.0


def with_suffix(path: str | Path, format: str) -> Path:
    """`path` with the extension of `format` (an extension that belongs to the format is kept as typed)."""
    path = Path(path)
    return path if path.suffix.lower() in _ACCEPTED_SUFFIXES[format] else path.with_name(path.name + SUFFIXES[format])


DEFAULT_DEPTH = {"fits": "float32", "png": "uint8", "tiff": "uint16", "jpeg": "uint8"}


def default_depth(format: str, preferred: str | None = None) -> str:
    """`preferred` if this format can hold it, else the usual choice for the format."""
    return preferred if preferred in DEPTHS[format] else DEFAULT_DEPTH[format]


def range_report(data: np.ndarray) -> tuple[float, float, int]:
    """(lowest, highest, number of missing values) of the finite data (exact: one pass over the image)."""
    flat = np.asarray(data).reshape(-1)
    ok = np.isfinite(flat)
    nan = int(flat.size - np.count_nonzero(ok))
    if not nan:
        return float(flat.min()), float(flat.max()), 0
    finite = flat[ok]
    if finite.size == 0:
        return 0.0, 0.0, nan
    return float(finite.min()), float(finite.max()), nan


def estimate_clipping(data: np.ndarray, settings: ExportSettings) -> float:
    """The fraction of values that would be cut with these settings (for a warning before saving; from a subsample)."""
    if settings.source == "stretched" or settings.depth == "float32" or settings.scaling == "normalize":
        return 0.0
    flat = np.asarray(data).reshape(-1)
    sample = flat[:: max(1, flat.size // 2_000_000)]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0
    return float(np.mean((sample < 0) | (sample > _MAXIMUM[settings.depth])))


def _prepare(data: np.ndarray, settings: ExportSettings, visible: np.ndarray | None):
    """The values to write as float64-free arrays of the chosen type, plus (clipped, nan) counts."""
    if settings.source == "stretched":
        if visible is None:
            raise ValueError("a stretched export needs the stretched picture (`visible`)")
        values = np.asarray(visible, dtype=np.float32)  # between 0 and 1
        unit = True
    else:
        values = np.asarray(data, dtype=np.float32)
        unit = False
    finite = np.isfinite(values)
    nan = int(values.size - np.count_nonzero(finite))
    if settings.source == "linear" and settings.scaling == "normalize":
        lo, hi = (float(values[finite].min()), float(values[finite].max())) if finite.any() else (0.0, 1.0)
        values = (values - np.float32(lo)) / np.float32(hi - lo if hi > lo else 1.0)
        unit = True
    if settings.depth == "float32":
        out = values.astype(np.float32, copy=True)
        return out, 0, nan
    maximum = _MAXIMUM[settings.depth]
    scaled = values * np.float32(maximum) if unit else values
    with np.errstate(invalid="ignore"):
        clipped = int(np.count_nonzero(finite & ((scaled < 0) | (scaled > maximum))))
    scaled = np.where(finite, scaled, 0.0)
    out = np.clip(np.floor(scaled + 0.5), 0, maximum).astype(np.uint8 if settings.depth == "uint8" else np.uint16)
    return out, clipped, nan


def _encode(array: np.ndarray, settings: ExportSettings) -> bytes:
    """A picture file's bytes: `array` is (H, W) or (3, H, W) with the rows in array order."""
    if array.ndim == 3:
        array = np.transpose(array, (1, 2, 0))[:, :, ::-1]  # planar RGB -> interleaved BGR, which is what OpenCV writes
    if settings.flip:
        array = array[::-1]
    array = np.ascontiguousarray(array)
    if settings.format == "png":
        ok, buffer = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    elif settings.format == "tiff":
        ok, buffer = cv2.imencode(".tiff", array, [cv2.IMWRITE_TIFF_COMPRESSION, 1])  # uncompressed: every reader opens it
    else:
        ok, buffer = cv2.imencode(".jpg", array, [cv2.IMWRITE_JPEG_QUALITY, int(settings.jpeg_quality)])
    if not ok:
        raise ValueError(f"{FORMAT_LABELS[settings.format]} 파일로 변환하지 못했습니다")
    return buffer.tobytes()


def export_image(
    path: str | Path,
    data: np.ndarray,
    header: fits.Header | None,
    settings: ExportSettings,
    visible: np.ndarray | None = None,
) -> ExportReport:
    """Write `data` (mono (H, W) or planar (3, H, W)) to `path` in the format and depth of `settings`.

    `visible` is the stretched picture (float 0..1, same layout and row order as `data`): needed when
    `settings.source == "stretched"`. The extension of `path` is corrected to the format. Returns what was done,
    including how many values had to be clipped.
    """
    settings.validate()
    data = np.asarray(data)
    if data.ndim not in (2, 3) or (data.ndim == 3 and data.shape[0] not in (1, 3)):
        raise ValueError("image must be mono (H, W) or planar colour (3, H, W)")
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
        visible = None if visible is None else np.asarray(visible)[0] if np.ndim(visible) == 3 else visible
    target = with_suffix(path, settings.format)
    array, clipped, nan = _prepare(data, settings, visible)
    notes = []
    if nan and settings.depth != "float32":
        notes.append(f"데이터가 없는 픽셀 {nan}개는 0으로 저장했습니다")
    elif nan and settings.format == "tiff":
        array = np.where(np.isfinite(array), array, 0.0).astype(np.float32)
        notes.append(f"데이터가 없는 픽셀 {nan}개는 0으로 저장했습니다 (TIFF는 빈 값을 저장하지 못합니다)")
    if clipped:
        share = 100.0 * clipped / array.size
        notes.append(f"범위를 벗어난 값 {clipped}개({share:.1f}%)를 잘라냈습니다" if share >= 0.1 else f"범위를 벗어난 값 {clipped}개(0.1% 미만)를 잘라냈습니다")
    target.parent.mkdir(parents=True, exist_ok=True)
    if settings.format == "fits":
        out_header = fits.Header(header) if header is not None else fits.Header()
        for key in ("BZERO", "BSCALE", "BLANK"):
            out_header.remove(key, ignore_missing=True)
        what = "stretched like the screen" if settings.source == "stretched" else "linear data" + (", range normalized" if settings.scaling == "normalize" else "")
        out_header["HISTORY"] = f"astrokit export: {settings.depth}, {what}"
        if settings.source == "stretched":
            out_header["ASKSTR"] = (True, "stretched for display, not linear")
        fits.PrimaryHDU(data=array, header=out_header).writeto(target, overwrite=True)
        size = target.stat().st_size
    else:
        payload = _encode(array, settings)
        target.write_bytes(payload)
        size = len(payload)
    return ExportReport(target, size, tuple(array.shape), clipped, nan, int(array.size), notes)
