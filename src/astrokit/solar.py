"""Solar stacking: align the frames of a SER video (or FITS frames) by the Sun itself and average them.

Nothing else is done to the frames: no calibration, no quality selection, only alignment and stacking. Two ways to
align, because a picture of the whole Sun and a close-up of a part of it have nothing in common to align by:

- full disc ("disc"): the limb is found in every frame (half-intensity crossings along 360 rays, a circle fitted
  through them) and the frames are moved so that the centres coincide. Accurate to a fraction of a pixel and
  independent of what is on the surface (flares, prominences, a smooth H-alpha disc).
- partial disc or close-up ("surface"): the disc does not fit the frame, so frames are matched by what they show:
  phase correlation of band-passed images, with sub-pixel peaks. A frame is compared with a *keyframe*; when the
  picture has drifted far from it (an untracked Sun crosses the field) a newer keyframe takes over, so the field
  may drift through the whole frame.

`mode="auto"` looks at a few frames and picks the first when the whole disc is in the picture. Frames are moved by
translation only (a few minutes of video hardly rotate) and averaged where they overlap; the result can keep the size of
one frame, cover only the area all frames share, or the whole area they swept.

Atmospheric turbulence bends different parts of a frame differently, which a single shift cannot undo. With `local=True`
every frame is then also aligned at many small squares (see `astrokit.solar_local`) and, if wished, only the sharpest
frames count at each square.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import scipy.fft as sfft
from astropy.io import fits

from astrokit.io import expand_frames
from astrokit.registration import _FOOTPRINT, _INTERPOLATION, INTERPOLATIONS, _resample
from astrokit.solar_local import LocalAligner, select_best
from astrokit.stacking import _open_frames, _output_header, _read_planes

MODES = ("auto", "disc", "surface")
CANVASES = ("frame", "common", "all")
Progress = Callable[[str, int, int], None]

_DISC_SIDE = 400  # the disc is first looked for in an image binned to about this many pixels on its short side
_RIM = 0.04  # the outer rim of the frame (a fraction of its size) must be sky for a disc to count as complete
_RAYS = 360
_MIN_DISC_RATIO = 0.85  # area of the bright region / area of the circle around it
_MAX_RADIUS_JITTER = 0.03  # a frame whose disc radius differs more than this from the median is not trusted
_CORRELATION_SIDE = 700  # images larger than this (short side) are binned for phase correlation
_MIN_CONFIDENCE = 7.0  # correlation peak in units of the surface's standard deviation (noise gives about 4 to 5)
_MOVING_LIMIT = 0.3  # the fixed pattern is removed when the pictures change over time by this fraction of their own contrast
_PATTERN_LIMIT = 0.5  # ... and when the medians of two halves of the frames resemble each other at least this much
_MAX_SHIFT = 0.25  # a keyframe is replaced when the picture is this far (fraction of the short side) from it


class SolarError(ValueError):
    """The frames cannot be aligned or stacked (message in Korean for the user)."""


@dataclass
class SolarSettings:
    mode: str = "auto"
    canvas: str = "frame"
    interpolation: str = "lanczos"
    first: int = 0  # frames of every SER file: from `first` ...
    last: int | None = None  # ... up to (not including) `last` ...
    every: int = 1  # ... every `every`th one
    bayer: str = "auto"  # colour-camera mosaics are debayered ("off" keeps them as they are)
    workers: int | None = None
    local: bool = False  # multi-point alignment against atmospheric turbulence
    ap_size: int = 64  # side of an alignment square in pixels
    search: int = 12  # how far (pixels) a square may move from where the whole-frame alignment put it
    keep: int = 100  # percent of the frames that count at every square (the sharpest ones); 100: all
    iterations: int = 1  # how often the stack is used as the new reference for the squares


@dataclass(frozen=True)
class Disc:
    x: float
    y: float
    radius: float
    complete: bool  # the whole disc is in the frame with sky around it
    spread: float = 0.0  # how far the limb points lie from the circle (rms, pixels)


@dataclass
class SolarResult:
    data: np.ndarray  # (H, W) or (3, H, W), float32; NaN where no frame had data
    header: fits.Header
    mode: str  # "disc" or "surface" (what auto chose)
    used: list[Path]
    failed: list[tuple[Path, str]]
    shifts: list[tuple[float, float]]  # of the used frames: where each frame's origin lands (pixels)
    coverage: np.ndarray  # frames averaged at every pixel
    discs: list[Disc] = field(default_factory=list)  # of the used frames in disc mode
    keyframes: int = 0  # surface mode: how many keyframes the alignment passed through
    local: dict | None = None  # multi-point alignment: what was measured (squares, share trusted, size of the shifts)


# -- finding the disc ------------------------------------------------------------------------------------------------


def _bin(image: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return image
    h, w = image.shape
    return cv2.resize(np.ascontiguousarray(image[: h // factor * factor, : w // factor * factor]),
                      (w // factor, h // factor), interpolation=cv2.INTER_AREA)


def _clean(image: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(image, dtype=np.float32)
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=float(np.nanmedian(data)) if np.isfinite(data).any() else 0.0)
    return data


def find_disc(image: np.ndarray) -> Disc | None:
    """The solar disc in a frame: a rough circle from the bright region, then the limb to a fraction of a pixel.

    Returns None when there is no bright region at all. `complete` is False when the disc is cut by the frame, when
    sky does not surround it, or when the picture is a surface with no sky (a close-up).
    """
    data = _clean(image)
    h, w = data.shape
    factor = max(1, min(h, w) // _DISC_SIDE)
    small = _bin(data, factor)
    low, high = np.percentile(small, [0.5, 99.5])
    if high <= low:
        return None
    u8 = np.clip((small - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (0, 0), 1.5)
    threshold, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (u8 > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    if radius < 8 or area <= 0:
        return None
    sh, sw = small.shape
    x, y, bw, bh = cv2.boundingRect(contour)
    inside = x > 1 and y > 1 and x + bw < sw - 1 and y + bh < sh - 1
    rim = max(2, int(_RIM * min(sh, sw)))
    edge = np.concatenate([mask[:rim].ravel(), mask[-rim:].ravel(), mask[:, :rim].ravel(), mask[:, -rim:].ravel()])
    sky_around = float(edge.mean()) < 0.1
    bright, dark = float(small[mask > 0].mean()), float(small[mask == 0].mean()) if (mask == 0).any() else float(small.mean())
    contrast = bright > 0 and (bright - dark) > 0.4 * abs(bright)
    ratio = area / (math.pi * radius * radius)
    rough = Disc((cx + 0.5) * factor - 0.5, (cy + 0.5) * factor - 0.5, radius * factor, False)
    if not (inside and sky_around and contrast and ratio >= _MIN_DISC_RATIO):
        return rough
    refined = _refine_limb(data, rough)
    return refined if refined is not None else rough


def _refine_limb(data: np.ndarray, rough: Disc) -> Disc | None:
    """Fit a circle through the points where the brightness falls to half between disc and sky, along many rays."""
    blur = cv2.GaussianBlur(data, (0, 0), 1.2)
    step = 0.5
    offsets = np.arange(-0.15 * rough.radius, 0.15 * rough.radius + 1e-6, step)
    angles = np.linspace(0, 2 * math.pi, _RAYS, endpoint=False)
    radii = rough.radius + offsets[None, :]
    map_x = (rough.x + radii * np.cos(angles)[:, None]).astype(np.float32)
    map_y = (rough.y + radii * np.sin(angles)[:, None]).astype(np.float32)
    profile = cv2.remap(blur, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    quarter = max(2, profile.shape[1] // 5)
    inner, outer = profile[:, :quarter].mean(axis=1), profile[:, -quarter:].mean(axis=1)
    level = (inner + outer) / 2
    contrast = inner - outer
    below = profile < level[:, None]
    index = below.argmax(axis=1)
    good = below.any(axis=1) & (index > 0) & (contrast > 0.3 * np.median(contrast)) & (contrast > 0)
    if good.sum() < 0.6 * _RAYS:
        return None
    rows = np.flatnonzero(good)
    j = index[rows]
    p0, p1 = profile[rows, j - 1], profile[rows, j]
    fraction = np.clip((p0 - level[rows]) / np.maximum(p0 - p1, 1e-12), 0.0, 1.0)
    distance = rough.radius + offsets[j - 1] + fraction * step
    px = rough.x + distance * np.cos(angles[rows])
    py = rough.y + distance * np.sin(angles[rows])
    keep = np.ones(len(px), bool)
    for _ in range(4):
        a, b, radius = _fit_circle(px[keep], py[keep])
        residual = np.hypot(px - a, py - b) - radius
        scale = 1.4826 * float(np.median(np.abs(residual[keep] - np.median(residual[keep]))))
        wanted = np.abs(residual) <= max(3 * scale, 0.25)
        if wanted.sum() < 0.5 * len(px) or (wanted == keep).all():
            break
        keep = wanted
    a, b, radius = _fit_circle(px[keep], py[keep])
    spread = float(np.sqrt(np.mean((np.hypot(px[keep] - a, py[keep] - b) - radius) ** 2)))
    return Disc(float(a), float(b), float(radius), True, spread)


def _fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares circle (centre x, centre y, radius) through points."""
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    matrix = np.column_stack([u, v, np.ones_like(u)])
    solution, *_ = np.linalg.lstsq(matrix, u * u + v * v, rcond=None)
    cx, cy = solution[0] / 2, solution[1] / 2
    return float(cx + mx), float(cy + my), float(math.sqrt(max(solution[2] + cx * cx + cy * cy, 0.0)))


# -- matching by what the frames show ------------------------------------------------------------------------------------


class _Correlator:
    """Phase correlation of band-passed pictures; a picture is turned into its spectrum once and compared many times."""

    def __init__(self, shape: tuple[int, int], factor: int | None = None):
        h, w = shape
        self.shape = shape
        self._gain: float | None = None
        self.factor = factor or max(1, math.ceil(min(h, w) / _CORRELATION_SIDE))
        self.size = (h // self.factor, w // self.factor)
        sh, sw = self.size
        self.padded = (sfft.next_fast_len(sh), sfft.next_fast_len(sw))
        self.window = np.outer(np.hanning(sh), np.hanning(sw)).astype(np.float32)
        fy = sfft.fftfreq(self.padded[0]).astype(np.float32)[:, None]
        fx = sfft.fftfreq(self.padded[1]).astype(np.float32)[None, :]
        self.lowpass = np.exp(-(fx * fx + fy * fy) / (2 * 0.12 ** 2)).astype(np.float32)  # no trust in the finest detail

    def noise_gain(self) -> float:
        """How much of a picture's pixel noise remains in its `band` (the binning and the filters average it down)."""
        if self._gain is None:
            white = np.random.default_rng(0).normal(0, 1, self.shape).astype(np.float32)
            self._gain = float(self.band(white).std())
        return self._gain

    def band(self, luma: np.ndarray) -> np.ndarray:
        """The picture without its brightness gradient and without the finest detail (binned, band-passed)."""
        image = _bin(_clean(luma), self.factor)
        fine = max(0.8, 1.2 / self.factor)
        coarse = 14.0 / self.factor
        return cv2.GaussianBlur(image, (0, 0), fine, borderType=cv2.BORDER_REFLECT)             - cv2.GaussianBlur(image, (0, 0), coarse, borderType=cv2.BORDER_REFLECT)

    def spectrum(self, luma: np.ndarray, static: np.ndarray | None = None) -> np.ndarray:
        """The spectrum of the windowed band-passed picture; `static` (a `band` of the fixed pattern) is taken out first."""
        return self.spectrum_of_band(self.band(luma), static)

    def spectrum_of_band(self, band: np.ndarray, static: np.ndarray | None = None) -> np.ndarray:
        if static is not None:
            band = band - static
        band = band - float(band.mean())
        band *= self.window
        padded = np.zeros(self.padded, np.float32)
        padded[: band.shape[0], : band.shape[1]] = band
        return sfft.fft2(padded)

    def shift(self, reference: np.ndarray, spectrum: np.ndarray) -> tuple[float, float, float]:
        """(dx, dy, confidence): content at x in the picture of `spectrum` lies at x + (dx, dy) in the reference."""
        cross = reference * np.conj(spectrum)
        magnitude = np.abs(cross)
        cross /= magnitude + 0.05 * float(magnitude.mean()) + 1e-20
        cross *= self.lowpass
        surface = sfft.ifft2(cross).real
        ph, pw = surface.shape
        peak = int(np.argmax(surface))
        py, px = divmod(peak, pw)
        top = float(surface[py, px])
        sigma = float(surface.std())
        confidence = (top - float(surface.mean())) / sigma if sigma > 0 else 0.0
        dy = py + _parabola(surface[(py - 1) % ph, px], top, surface[(py + 1) % ph, px])
        dx = px + _parabola(surface[py, (px - 1) % pw], top, surface[py, (px + 1) % pw])
        dy = dy - ph if dy > ph / 2 else dy
        dx = dx - pw if dx > pw / 2 else dx
        return float(dx * self.factor), float(dy * self.factor), confidence


def noise_level(image: np.ndarray) -> float:
    """Pixel noise of a picture (Immerkaer's estimate: the response to a mask that cancels smooth structure)."""
    data = _clean(image)
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    response = cv2.filter2D(data, cv2.CV_32F, mask)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2) / 6 * np.abs(response).mean())


def fixed_pattern(correlator: _Correlator, luma: Callable[[int], np.ndarray], count: int, samples: int = 40) -> np.ndarray | None:
    """What stays at the same place in the pictures (dust on the sensor, row noise): the median of band-passed frames.

    Such a pattern correlates at zero shift and pulls every match towards "no movement". It is taken out only when
    (1) the pictures change over time by clearly more than noise would (otherwise the median *is* the picture) and
    (2) the medians of two halves of the sample resemble each other (a real pattern is in every frame; the median of a
    moving picture is just a different smear each time). Otherwise None.
    """
    if count < 8:
        return None
    chosen = np.unique(np.linspace(0, count - 1, min(samples, count)).astype(int))
    lumas = [luma(int(i)) for i in chosen]
    bands = np.stack([correlator.band(image) for image in lumas])
    own = float(np.median(bands.reshape(len(chosen), -1).std(axis=1)))
    if own <= 0:
        return None
    noise = float(np.median([noise_level(image) for image in lumas[:6]])) * correlator.noise_gain()
    change = float(np.median(bands.std(axis=0, ddof=1)))
    moving = math.sqrt(max(change * change - noise * noise, 0.0))
    if moving < _MOVING_LIMIT * own:
        return None
    # a real fixed pattern shows up in the median of any half of the frames; a moving picture does not (its two medians
    # are different smeared pictures)
    first, second = np.median(bands[0::2], axis=0), np.median(bands[1::2], axis=0)
    first, second = first - first.mean(), second - second.mean()
    norm = float(np.sqrt((first * first).sum() * (second * second).sum()))
    if norm <= 0 or float((first * second).sum()) / norm < _PATTERN_LIMIT:
        return None
    return _refine_pattern(correlator, bands, np.median(bands, axis=0))


def _translate(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The picture with its content moved by (dx, dy) pixels (linear interpolation, edges repeated)."""
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _refine_pattern(correlator: _Correlator, bands: np.ndarray, pattern: np.ndarray, rounds: int = 2) -> np.ndarray:
    """A pattern without leftovers of the moving picture.

    The plain median still contains a faint, smeared copy of the picture, and frames that sit near the median position
    lose their picture when it is subtracted. So the sample frames are aligned with each other, their median is the
    picture alone, and what is left of every frame after taking that away is the pattern (median over the frames).
    """
    n, factor = len(bands), correlator.factor
    for _ in range(rounds):
        spectra = [correlator.spectrum_of_band(band, pattern) for band in bands]
        reference = n // 2
        offsets = [(0.0, 0.0) if k == reference else correlator.shift(spectra[reference], spectra[k])[:2] for k in range(n)]
        picture = np.median(np.stack([_translate(band, dx / factor, dy / factor) for band, (dx, dy) in zip(bands, offsets)]), axis=0)
        residue = np.stack([band - _translate(picture, -dx / factor, -dy / factor) for band, (dx, dy) in zip(bands, offsets)])
        pattern = np.median(residue, axis=0)
    return pattern


def _parabola(left: float, centre: float, right: float) -> float:
    """Where the top of a Gaussian peak through three equally spaced samples lies, relative to the middle one (-0.5..0.5).

    The correlation peak of a low-passed picture is a Gaussian, whose logarithm is exactly a parabola.
    """
    if min(left, centre, right) <= 0:  # not a clean peak: plain parabola
        denominator = left - 2 * centre + right
        return 0.0 if denominator == 0 else float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
    a, b, c = math.log(left), math.log(centre), math.log(right)
    denominator = a - 2 * b + c
    return 0.0 if denominator == 0 else float(np.clip(0.5 * (a - c) / denominator, -0.5, 0.5))


# -- the work --------------------------------------------------------------------------------------------------------


def _check(settings: SolarSettings) -> None:
    if settings.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if settings.canvas not in CANVASES:
        raise ValueError(f"canvas must be one of {CANVASES}")
    if settings.interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    if not 16 <= settings.ap_size <= 512 or not 1 <= settings.search <= 64 or not 1 <= settings.keep <= 100 or not 1 <= settings.iterations <= 4:
        raise ValueError("ap_size must be 16..512, search 1..64, keep 1..100 and iterations 1..4")


def _canvas(offsets: Sequence[tuple[float, float]], shape: tuple[int, int], kind: str, margin: int = 0) -> tuple[int, int, int, int]:
    """(origin x, origin y, width, height) of the result in the aligned coordinates the offsets are given in.

    `margin`: the border of every frame that interpolation cannot use (it is cut off the area all frames share).
    """
    h, w = shape
    xs, ys = np.array([o[0] for o in offsets]), np.array([o[1] for o in offsets])
    if kind == "frame":
        return int(round(float(np.median(xs)))), int(round(float(np.median(ys)))), w, h
    if kind == "common":
        ox, oy = math.ceil(xs.max()) + margin, math.ceil(ys.max()) + margin
        width, height = math.floor(xs.min()) + w - margin - ox, math.floor(ys.min()) + h - margin - oy
        if width < 8 or height < 8:
            raise SolarError("모든 프레임이 겹치는 영역이 없습니다. 결과 크기를 '프레임 크기'나 '전체 범위'로 바꾸세요")
        return ox, oy, width, height
    ox, oy = math.floor(xs.min()), math.floor(ys.min())
    return ox, oy, math.ceil(xs.max()) + w - ox, math.ceil(ys.max()) + h - oy


def _is_disc_series(discs: list[Disc | None]) -> bool:
    return bool(discs) and all(d is not None and d.complete for d in discs)


def stack_solar(
    paths: Sequence[str | Path],
    settings: SolarSettings | None = None,
    *,
    progress: Progress | None = None,
) -> SolarResult:
    """Align the frames by the Sun and average them. `progress("align" | "stack", done, total)` may raise to cancel."""
    settings = settings or SolarSettings()
    _check(settings)
    frames_list = expand_frames(paths, start=settings.first, stop=settings.last, step=max(1, settings.every))
    if len(frames_list) < 2:
        raise SolarError("합성하려면 프레임이 2장 이상 필요합니다")
    frames = _open_frames(frames_list, "stack_solar", settings.workers, settings.bayer)
    h, w = frames.shape
    workers = frames.workers
    count = len(frames.paths)
    nothing = lambda data, y0, y1: None  # noqa: E731 - frames are used as they come (no dark, no flat)

    def luma(i: int) -> np.ndarray:
        return _read_planes(frames, i, nothing, 0, h)[frames.detect_plane]

    report = progress or (lambda *_: None)
    mode = settings.mode
    if mode == "auto":
        probes = sorted({0, count // 2, count - 1})
        mode = "disc" if _is_disc_series([find_disc(luma(i)) for i in probes]) else "surface"

    failed: list[tuple[Path, str]] = []
    discs: dict[int, Disc] = {}
    keyframes = 0
    offsets: dict[int, tuple[float, float]] = {}
    if mode == "disc":
        found = _find_discs(luma, count, workers, report)
        complete = {i: d for i, d in enumerate(found) if d is not None and d.complete}
        if not complete:
            raise SolarError("원반 전체가 보이는 프레임이 없습니다. 모드를 '부분 원반·확대'로 바꿔 보세요")
        radius = float(np.median([d.radius for d in complete.values()]))
        for i, d in enumerate(found):
            if d is None:
                failed.append((frames.paths[i], "원반을 찾지 못함"))
            elif not d.complete:
                failed.append((frames.paths[i], "원반이 잘렸거나 구름·가장자리에 가려짐"))
            elif abs(d.radius - radius) > _MAX_RADIUS_JITTER * radius:
                failed.append((frames.paths[i], f"원반 크기가 다른 프레임과 다름 ({d.radius:.1f} / {radius:.1f}픽셀)"))
            else:
                discs[i] = d
        cx = float(np.median([d.x for d in discs.values()]))
        cy = float(np.median([d.y for d in discs.values()]))
        offsets = {i: (cx - d.x, cy - d.y) for i, d in discs.items()}
    else:
        offsets, failed, keyframes = _align_surface(frames, luma, count, workers, report)
    if len(offsets) < 2:
        raise SolarError("정렬에 성공한 프레임이 2장 미만입니다" + (f" ({failed[0][1]})" if failed else ""))

    used = sorted(offsets)
    margin = _FOOTPRINT[settings.interpolation] + (settings.search if settings.local else 0)
    ox, oy, width, height = _canvas([offsets[i] for i in used], (h, w), settings.canvas, margin)
    layout = _Layout(frames, offsets, ox, oy, width, height, settings, nothing, workers, margin)
    local = None
    if settings.local:
        data, counts, added, dropped, local = _local_stack(layout, used, luma, report)
    else:
        data, counts, added, dropped = _stack_pass(layout, used, lambda done, total: report("stack", done, total))
    failed += [(frames.paths[i], "결과 영역과 겹치지 않음") for i in dropped]
    channels = frames.channels
    header = _output_header(frames.readers[used[0]].header, frames)
    header["NCOMBINE"] = (added, "number of frames combined")
    header["STACKCNT"] = (added, "number of frames in the stack")
    last = frames.readers[used[-1]].header.get("DATE-OBS")
    if last:
        header["DATE-END"] = (last, "UTC time of the last frame")
    header["HISTORY"] = (f"astrokit solar stack mode={mode} frames={added}/{count} canvas={settings.canvas} "
                         f"interpolation={settings.interpolation}")
    if local:
        header["HISTORY"] = (f"astrokit multi-point alignment: squares of {settings.ap_size}px, sharpest {settings.keep}% per square, "
                             f"{settings.iterations} round(s)")
    used_paths = [frames.paths[i] for i in used]
    return SolarResult(data if channels > 1 else data[0], header, mode, used_paths, failed, [offsets[i] for i in used],
                       counts.astype(np.uint16) if counts.max() < 65536 else counts, [discs[i] for i in used if i in discs], keyframes, local)


@dataclass
class _Layout:
    """Everything a stacking pass needs: the frames, where each lands on the canvas, and how."""

    frames: object
    offsets: dict
    ox: int
    oy: int
    width: int
    height: int
    settings: SolarSettings
    nothing: Callable
    workers: int
    margin: int  # frame border that cannot be used (interpolation, and the search range of the local squares)


def _stack_pass(layout: _Layout, used: Sequence[int], tick: Callable[[int, int], None], fields=None):
    """Average the frames on the canvas. `fields.get(i)` gives (dx, dy, weight) maps for the local alignment (or None).

    Returns (data (C, H, W) with NaN where no frame had data, frames per pixel, frames added, indices of frames that missed the canvas).
    """
    frames, settings = layout.frames, layout.settings
    h, w = frames.shape
    width, height, channels = layout.width, layout.height, frames.channels
    big = channels * width * height > 60_000_000
    total = np.zeros((channels, height, width), np.float32 if big else np.float64)
    counts = np.zeros((height, width), np.uint32)
    weights = np.zeros((height, width), np.float32) if fields is not None else None
    flags = _INTERPOLATION[settings.interpolation]
    margin = layout.margin

    def warped(i: int):
        planes = _read_planes(frames, i, layout.nothing, 0, h)
        tx, ty = layout.offsets[i][0] - layout.ox, layout.offsets[i][1] - layout.oy
        x0, x1 = max(0, math.ceil(tx + margin)), min(width, math.floor(tx + w - 1 - margin) + 1)
        y0, y1 = max(0, math.ceil(ty + margin)), min(height, math.floor(ty + h - 1 - margin) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        if fields is None:
            matrix = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
            out = np.stack([_resample(np.ascontiguousarray(p, dtype=np.float32), matrix, (width, height), flags)[y0:y1, x0:x1]
                            for p in planes])
            return out, (x0, x1, y0, y1), None
        dx, dy, weight = fields.get(i)
        map_x = (np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(tx) - dx[y0:y1, x0:x1]).astype(np.float32)
        map_y = (np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(ty) - dy[y0:y1, x0:x1]).astype(np.float32)
        out = np.stack([cv2.remap(np.ascontiguousarray(p, dtype=np.float32), map_x, map_y, flags, borderMode=cv2.BORDER_REFLECT)
                        for p in planes])
        return out, (x0, x1, y0, y1), weight[y0:y1, x0:x1]

    added, dropped, done = 0, [], 0
    tick(0, len(used))
    with ThreadPoolExecutor(layout.workers) as pool:
        pending: list = []
        order = iter(used)
        try:
            for _ in range(layout.workers * 2):
                i = next(order, None)
                if i is None:
                    break
                pending.append((i, pool.submit(warped, i)))
            while pending:
                i, future = pending.pop(0)
                result = future.result()
                nxt = next(order, None)
                if nxt is not None:
                    pending.append((nxt, pool.submit(warped, nxt)))
                if result is None:
                    dropped.append(i)
                else:
                    out, (x0, x1, y0, y1), weight = result
                    if weight is None:
                        total[:, y0:y1, x0:x1] += out
                    else:
                        total[:, y0:y1, x0:x1] += out * weight[None]
                        weights[y0:y1, x0:x1] += weight
                    counts[y0:y1, x0:x1] += 1
                    added += 1
                done += 1
                tick(done, len(used))
        except BaseException:
            for _, future in pending:
                future.cancel()
            raise
    with np.errstate(invalid="ignore", divide="ignore"):
        data = (total / (weights if weights is not None else counts)[None]).astype(np.float32)
    data[:, counts == 0] = np.nan
    return data, counts, added, dropped


class _Fields:
    """The local alignment of every frame as smooth maps over the canvas (made when a frame is warped)."""

    def __init__(self, aligner: LocalAligner, rows: dict, shifts: np.ndarray, reliable: np.ndarray, weights: np.ndarray):
        self.aligner, self.rows = aligner, rows
        self.shifts, self.reliable, self.weights = shifts, reliable, weights

    def get(self, i: int):
        row = self.rows[i]
        field = self.aligner.dense(self.shifts[row], self.reliable[row])
        weight = self.aligner.dense(self.weights[row])
        return np.ascontiguousarray(field[..., 0]), np.ascontiguousarray(field[..., 1]), np.ascontiguousarray(weight)


_FLOOR = 0.02  # frames that are not among the sharpest still count a little, so that no pixel is left without data


def _local_stack(layout: _Layout, used: list[int], luma: Callable[[int], np.ndarray], report):
    """Multi-point alignment: measure every frame's squares against the stack, then stack with the local shifts applied."""
    settings, frames = layout.settings, layout.frames
    h, w = frames.shape
    count = len(used)
    reference_frames = used[:: max(1, count // 120)]
    rounds = settings.iterations
    total_work = len(reference_frames) + rounds * 2 * count
    progress_done = 0

    def tick_for(offset: int):
        return lambda done, total: report("local", offset + done, total_work)

    correlator = _Correlator(frames.shape)
    noise_band = noise_level(luma(used[count // 2])) * correlator.noise_gain()
    aligner = LocalAligner(correlator, (layout.height, layout.width), settings.ap_size, settings.search, noise_band)

    plain = _stack_pass(layout, reference_frames, tick_for(progress_done))
    progress_done += len(reference_frames)
    data, counts, added, dropped = plain
    stats = None
    for _ in range(rounds):
        reference = data[frames.detect_plane]
        reference = np.nan_to_num(reference, nan=float(np.nanmedian(reference)) if np.isfinite(reference).any() else 0.0)
        aligner.set_reference(reference)
        measured = _measure_all(layout, used, luma, aligner, tick_for(progress_done))
        progress_done += count
        shifts = np.stack([m.shifts.reshape(aligner.ny, aligner.nx, 2) for m in measured])
        reliable = np.stack([aligner.reliable(m) for m in measured])
        quality = np.stack([m.quality for m in measured])
        chosen = select_best(quality, reliable.reshape(count, -1), settings.keep).reshape(count, aligner.ny, aligner.nx)
        weights = np.where(chosen, 1.0, _FLOOR).astype(np.float32)
        fields = _Fields(aligner, {i: k for k, i in enumerate(used)}, shifts, reliable, weights)
        data, counts, added, dropped = _stack_pass(layout, used, tick_for(progress_done), fields)
        progress_done += count
        moved = np.hypot(shifts[..., 0], shifts[..., 1])[reliable]
        stats = {"squares": aligner.count, "size": aligner.step * 2, "trusted": float(reliable.mean()),
                 "mean_shift": float(moved.mean()) if moved.size else 0.0, "max_shift": float(moved.max()) if moved.size else 0.0,
                 "rounds": rounds, "keep": settings.keep}
    return data, counts, added, dropped, stats


def _measure_all(layout: _Layout, used: list[int], luma, aligner: LocalAligner, tick):
    """Every frame's patch measurements against the reference, frames moved onto the canvas by their whole-frame offsets."""
    results: list = [None] * len(used)
    flags = cv2.INTER_CUBIC

    def measure(k: int):
        i = used[k]
        moved = cv2.warpAffine(np.ascontiguousarray(luma(i), dtype=np.float32),
                               np.float32([[1, 0, layout.offsets[i][0] - layout.ox], [0, 1, layout.offsets[i][1] - layout.oy]]),
                               (layout.width, layout.height), flags=flags, borderMode=cv2.BORDER_REFLECT)
        return aligner.measure(moved)

    tick(0, len(used))
    with ThreadPoolExecutor(layout.workers) as pool:
        futures = [pool.submit(measure, k) for k in range(len(used))]
        try:
            for k, future in enumerate(futures):
                results[k] = future.result()
                tick(k + 1, len(used))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results


def _find_discs(luma, count: int, workers: int, report) -> list[Disc | None]:
    found: list[Disc | None] = [None] * count
    report("align", 0, count)
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(lambda i=i: find_disc(luma(i))) for i in range(count)]
        try:
            for i, future in enumerate(futures):
                found[i] = future.result()
                report("align", i + 1, count)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return found


def _align_surface(frames, luma, count: int, workers: int, report):
    """Offsets of the frames found by phase correlation against keyframes: ({index: (dx, dy)}, failed, keyframe count)."""
    correlator = _Correlator(frames.shape)
    report("align", 0, count)
    static = fixed_pattern(correlator, luma, count)
    limit = _MAX_SHIFT * min(frames.shape)
    offsets: dict[int, tuple[float, float]] = {}
    failed: list[tuple[Path, str]] = []

    def prepare(i: int):
        try:
            return correlator.spectrum(luma(i), static), ""
        except (ValueError, OSError) as error:
            return None, str(error)

    report("align", 0, count)
    key_spectrum, key_offset, keyframes = None, (0.0, 0.0), 0
    previous = None  # (index, spectrum, offset) of the last frame that was aligned
    with ThreadPoolExecutor(min(workers, 4)) as pool:
        futures = [pool.submit(prepare, i) for i in range(min(count, 8))]
        try:
            for i in range(count):
                spectrum, problem = futures[i].result()
                if i + 8 < count:
                    futures.append(pool.submit(prepare, i + 8))
                futures[i] = None  # the spectrum is large: let go of it once it has been used
                report("align", i + 1, count)
                if spectrum is None:
                    failed.append((frames.paths[i], problem or "읽을 수 없음"))
                    continue
                if key_spectrum is None:
                    key_spectrum, key_offset, keyframes = spectrum, (0.0, 0.0), 1
                    offsets[i] = key_offset
                    previous = (i, spectrum, key_offset)
                    continue
                dx, dy, confidence = correlator.shift(key_spectrum, spectrum)
                if (confidence < _MIN_CONFIDENCE or math.hypot(dx, dy) > 2 * limit) and previous is not None and previous[1] is not key_spectrum:
                    # too far from the keyframe to match: the last aligned frame becomes the keyframe and the match is tried again
                    key_spectrum, key_offset = previous[1], previous[2]
                    keyframes += 1
                    dx, dy, confidence = correlator.shift(key_spectrum, spectrum)
                if confidence < _MIN_CONFIDENCE:
                    failed.append((frames.paths[i], f"무늬가 맞지 않음 (신뢰도 {confidence:.1f})"))
                    continue
                offset = (key_offset[0] + dx, key_offset[1] + dy)
                offsets[i] = offset
                previous = (i, spectrum, offset)
                if math.hypot(dx, dy) > limit:  # the picture has moved far from the keyframe: start from this frame
                    key_spectrum, key_offset = spectrum, offset
                    keyframes += 1
        except BaseException:
            for future in futures:
                if future is not None:
                    future.cancel()
            raise
    return offsets, failed, keyframes


def default_workers() -> int:
    return max(1, min(8, os.cpu_count() or 4))
