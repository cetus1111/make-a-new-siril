"""Background (sky gradient) extraction.

A stacked image usually carries a smooth additive gradient (light pollution, moon glow, vignetting
leftovers). The gradient is estimated and removed in four steps:

1. The image is cut into a grid of cells and each cell gets a robust background level (a clipped median,
   so stars do not count).
2. A smooth surface (polynomial or thin-plate RBF) is fitted through the cell levels. Cells that stand out
   above the fit (nebulae, bright galaxy parts, star clusters) are thrown away and the fit is repeated,
   so the surface follows the sky and not the target.
3. The surface is evaluated on a coarse grid and enlarged to the image size.
4. It is subtracted (additive gradients) or divided out (multiplicative ones), keeping the median sky level.

Everything works on the CPU and takes a second or two for a 24 MP image because only a subsample of the
pixels is needed to measure a smooth surface. Colour images (channels first) are handled per channel.

The third model, "ai", replaces steps 1 to 3 by a neural network (a GraXpert background model, see
`astrokit.ai_background`) that looks at the whole picture and answers with the sky surface; step 4 is the same.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MODELS = ("polynomial", "rbf", "ai")
CORRECTIONS = ("subtract", "divide")
_WORKING_PIXELS = 2_000_000  # the image is subsampled to about this many pixels for measuring cells
_MAX_ITERATIONS = 10
_LOW_TOLERANCE = 3.0  # cells this far BELOW the fit are noise or dead areas, not nebulae
_EVALUATION_STEP = 16  # the surface is computed every this many pixels and enlarged to full size


@dataclass
class BackgroundSettings:
    model: str = "polynomial"  # "polynomial", "rbf" or "ai"
    order: int = 3  # polynomial degree (1 = tilted plane)
    grid: int = 12  # cells along the longer side of the image
    tolerance: float = 2.5  # cells more than this many sigma above the fit are not background
    smoothing: float = 0.01  # rbf only: 0 passes through every cell, larger = stiffer surface (in units of the cell scatter)
    correction: str = "subtract"  # "subtract" or "divide"
    ai_model: str = ""  # "ai" only: the model file; empty = find GraXpert's

    def validate(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}; choose from {MODELS}")
        if self.correction not in CORRECTIONS:
            raise ValueError(f"unknown correction {self.correction!r}; choose from {CORRECTIONS}")
        if not 1 <= self.order <= 6:
            raise ValueError("order must be 1..6")
        if self.grid < 3:
            raise ValueError("grid must be at least 3")
        if self.tolerance <= 0:
            raise ValueError("tolerance must be positive")


@dataclass
class Samples:
    """The grid cells of one channel: centre positions (pixels), levels and whether the fit kept them."""

    x: np.ndarray
    y: np.ndarray
    level: np.ndarray
    used: np.ndarray


@dataclass
class BackgroundResult:
    corrected: np.ndarray
    background: np.ndarray
    samples: list[Samples]  # one per channel
    sky_level: list[float]  # the median background of each channel (what was kept / divided to)
    rms: list[float]  # scatter of the used cells around the surface, in image units

    @property
    def used(self) -> int:
        return int(sum(s.used.sum() for s in self.samples))

    @property
    def total(self) -> int:
        return int(sum(len(s.level) for s in self.samples))


def _clipped_median(values: np.ndarray) -> float:
    """Median of the sky pixels in a cell: bright pixels (stars) are clipped away iteratively."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    level = float(np.median(values))
    for _ in range(4):
        spread = 1.4826 * float(np.median(np.abs(values - level)))
        if spread <= 0:
            break
        kept = values[(values < level + 2.0 * spread) & (values > level - 3.0 * spread)]
        if kept.size < 0.3 * values.size or kept.size == values.size:
            break
        values = kept
        level = float(np.median(values))
    return level


def _measure_cells(plane: np.ndarray, grid: int, report=None) -> Samples:
    height, width = plane.shape
    step = max(1, int(round(np.sqrt(height * width / _WORKING_PIXELS))))
    small = plane[::step, ::step]
    sh, sw = small.shape
    long_side = max(sh, sw)
    nx = max(3, round(grid * sw / long_side))
    ny = max(3, round(grid * sh / long_side))
    xe = np.linspace(0, sw, nx + 1).astype(int)
    ye = np.linspace(0, sh, ny + 1).astype(int)
    xs, ys, levels = [], [], []
    for j in range(ny):
        for i in range(nx):
            cell = small[ye[j]:ye[j + 1], xe[i]:xe[i + 1]]
            if cell.size == 0 or np.isfinite(cell).sum() < 0.5 * cell.size:
                continue  # mostly outside the stacked area
            level = _clipped_median(cell.ravel())
            if np.isfinite(level):
                xs.append((xe[i] + xe[i + 1]) / 2 * step)
                ys.append((ye[j] + ye[j + 1]) / 2 * step)
                levels.append(level)
        if report:
            report(j + 1, ny)
    return Samples(np.array(xs), np.array(ys), np.array(levels, dtype=np.float64), np.zeros(len(levels), bool))


def _terms(x: np.ndarray, y: np.ndarray, order: int) -> np.ndarray:
    return np.stack([x**i * y**j for i in range(order + 1) for j in range(order + 1 - i)], axis=-1)


def _normalized(x, y, width: int, height: int):
    return 2.0 * np.asarray(x) / width - 1.0, 2.0 * np.asarray(y) / height - 1.0


def _fit_function(model: str, order: int, smoothing: float, x, y, z):
    """A function (x, y) -> surface through the points (x, y, z), all in normalized coordinates."""
    if model == "polynomial":
        coefficients, *_ = np.linalg.lstsq(_terms(x, y, order), z, rcond=None)
        return lambda qx, qy: _terms(qx, qy, order) @ coefficients
    from scipy.interpolate import RBFInterpolator

    centre = float(np.median(z))
    scale = float(1.4826 * np.median(np.abs(z - centre))) or 1.0
    rbf = RBFInterpolator(np.stack([x, y], axis=-1), (z - centre) / scale, kernel="thin_plate_spline",
                          smoothing=smoothing, degree=1)

    def evaluate(qx, qy):
        flat = np.stack([np.ravel(qx), np.ravel(qy)], axis=-1)
        return (rbf(flat) * scale + centre).reshape(np.shape(qx))

    return evaluate


def _minimum_points(settings: BackgroundSettings) -> int:
    if settings.model == "polynomial":
        return 2 * (settings.order + 1) * (settings.order + 2) // 2
    return 12


def _fit_samples(samples: Samples, width: int, height: int, settings: BackgroundSettings):
    """Fit the surface, dropping cells that rise above it, until the set of cells stops changing."""
    x, y = _normalized(samples.x, samples.y, width, height)
    z = samples.level
    need = _minimum_points(settings)
    if len(z) < need:
        raise ValueError(f"배경으로 쓸 수 있는 칸이 {len(z)}개뿐입니다 (필요 {need}개 이상). 격자 칸 수를 늘리거나 차수를 낮추세요")
    keep = np.ones(len(z), bool)
    function = None
    # A flexible surface would bend up into the nebula and never see it as an outlier, so the cells are
    # chosen with a stiff polynomial; the RBF is fitted afterwards through the cells that were kept.
    rejecting = ("polynomial", min(settings.order, 3)) if settings.model == "rbf" else (settings.model, settings.order)
    for _ in range(_MAX_ITERATIONS):
        function = _fit_function(*rejecting, settings.smoothing, x[keep], y[keep], z[keep])
        residual = z - function(x, y)
        spread = 1.4826 * float(np.median(np.abs(residual[keep] - np.median(residual[keep]))))
        spread = max(spread, 1e-9 * max(1.0, float(np.abs(z).max())))
        new_keep = (residual < settings.tolerance * spread) & (residual > -_LOW_TOLERANCE * spread)
        if new_keep.sum() < need:
            # too strict to keep a fit: keep the cells closest to the surface instead of giving up
            new_keep = np.zeros(len(z), bool)
            new_keep[np.argsort(np.abs(residual))[:need]] = True
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    samples.used = keep
    if settings.model == "rbf":
        function = _fit_function("rbf", settings.order, settings.smoothing, x[keep], y[keep], z[keep])
    rms =float(np.sqrt(np.mean((z[keep] - function(x[keep], y[keep])) ** 2)))
    return function, rms


def _surface(function, width: int, height: int) -> np.ndarray:
    gw = max(2, int(np.ceil(width / _EVALUATION_STEP)))
    gh = max(2, int(np.ceil(height / _EVALUATION_STEP)))
    qx, qy = _normalized((np.arange(gw) + 0.5) * width / gw, (np.arange(gh) + 0.5) * height / gh, width, height)
    coarse = function(*np.meshgrid(qx, qy)).astype(np.float32)
    return cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)


def _apply(plane: np.ndarray, surface: np.ndarray, correction: str):
    sky = float(np.median(surface))
    if correction == "subtract":
        return plane - surface + np.float32(sky), sky
    safe = np.where(surface > 1e-12 * max(1.0, abs(sky)), surface, np.nan)
    return (plane / safe * np.float32(sky)).astype(np.float32), sky


def extract_background(image: np.ndarray, settings: BackgroundSettings | None = None, *, progress=None) -> BackgroundResult:
    """Remove the sky gradient from a mono (H, W) or colour (C, H, W) image; see the module docstring.

    `progress(stage, done, total)` is called with stage "sample" (cells measured), "fit" and "apply".
    """
    settings = settings or BackgroundSettings()
    settings.validate()
    data = np.asarray(image, dtype=np.float32)
    if data.ndim not in (2, 3):
        raise ValueError("image must be 2D (H, W) or 3D (channels, H, W)")
    planes = data[None] if data.ndim == 2 else data
    report = progress or (lambda *_: None)
    if settings.model == "ai":
        return _extract_with_ai(data, planes, settings, report)
    corrected, backgrounds, samples, skies, rmss = [], [], [], [], []
    channels = len(planes)
    for index, plane in enumerate(planes):
        height, width = plane.shape
        cells = _measure_cells(plane, settings.grid, lambda done, total, i=index: report("sample", i * total + done, channels * total))
        report("fit", index, channels)
        function, rms = _fit_samples(cells, width, height, settings)
        surface = _surface(function, width, height)
        report("apply", index, channels)
        result, sky = _apply(plane, surface, settings.correction)
        corrected.append(result)
        backgrounds.append(surface)
        samples.append(cells)
        skies.append(sky)
        rmss.append(rms)
    shape_back = (lambda arrays: arrays[0] if data.ndim == 2 else np.stack(arrays))
    return BackgroundResult(shape_back(corrected).astype(np.float32), shape_back(backgrounds), samples, skies, rmss)


def _extract_with_ai(data: np.ndarray, planes: np.ndarray, settings: BackgroundSettings, report) -> BackgroundResult:
    """The "ai" model: the network gives the surface of every channel; it is applied like any other surface."""
    from astrokit.ai_background import ai_surfaces  # onnxruntime is only needed when this model is chosen

    surfaces = ai_surfaces(planes, settings.ai_model or None, progress=report)
    corrected, skies = [], []
    for index, (plane, surface) in enumerate(zip(planes, surfaces)):
        report("apply", index, len(planes))
        result, sky = _apply(plane, surface, settings.correction)
        corrected.append(result)
        skies.append(sky)
    shape_back = (lambda arrays: arrays[0] if data.ndim == 2 else np.stack(arrays))
    return BackgroundResult(shape_back(corrected).astype(np.float32), shape_back(list(surfaces)), [], skies, [])
