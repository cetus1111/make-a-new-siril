"""Star-based image registration: detect stars, estimate a transform, warp onto the reference.

Matrices are 3x3 and map frame pixel coordinates to reference pixel coordinates (x right, y down,
integer coordinates are pixel centers). Registration works on mono images or planar (C, H, W) arrays;
Bayer data must be debayered first, because warping a mosaic destroys the color pattern.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import astroalign
import cv2
import numpy as np
import sep
from scipy.spatial import cKDTree

MODELS = ("shift", "similarity", "affine", "homography")
_INTERPOLATION = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


INTERPOLATIONS = tuple(_INTERPOLATION)
_FOOTPRINT = {"nearest": 0, "linear": 1, "cubic": 2, "lanczos": 4}
_THRESHOLDS = (80.0, 40.0, 20.0, 10.0, 5.0)
_BIN_PIXELS = 4_000_000
_MIN_BINNED_STARS = 20


class RegistrationError(ValueError):
    """Raised when too few stars are found or no consistent transform exists."""


@dataclass
class Registration:
    matrix: np.ndarray
    n_stars: int
    rms: float
    model: str

    @property
    def translation(self) -> tuple[float, float]:
        return float(self.matrix[0, 2]), float(self.matrix[1, 2])

    @property
    def rotation_deg(self) -> float:
        return math.degrees(math.atan2(self.matrix[1, 0], self.matrix[0, 0]))

    @property
    def scale(self) -> float:
        return math.hypot(self.matrix[0, 0], self.matrix[1, 0])


def detect_stars(
    image: np.ndarray,
    *,
    max_stars: int = 200,
    threshold: float | None = None,
    min_area: int = 5,
    max_elongation: float = 2.0,
    max_concentration: float = 0.6,
    saturation: float | None = None,
    bin_factor: int | None = None,
) -> np.ndarray:
    """Return an (N, 3) array of x, y, flux for the brightest round, unsaturated stars, brightest first.

    threshold: detection level in sigmas above the background. By default it starts high and is
    lowered (80, 40, 20, 10, 5) only until `max_stars` usable stars are found: extraction time grows
    quickly as the level drops (4.9 s at 5 sigma, 0.3 s at 40 sigma on a 6.5 MP M31 frame) and the
    brightest stars also give the most precise centers.
    max_concentration: reject objects whose peak pixel holds more than this fraction of their flux.
    A hot pixel holds all of it; even a badly undersampled star (FWHM 1.4 px) stays below 0.5.
    bin_factor: candidates are found on an image block-averaged by this factor (4x less data for 2),
    then every center is refined on the full-resolution pixels, so precision is unchanged. Default:
    2 for images of 4 MP or more, otherwise 1 (off): at 6.3 MP (45 colour-camera frames) it cuts
    detection from 259 to 85 ms per frame, while on a 1.6 MP frame whose stars are only ~1.5 px wide
    the binned search finds too few stars and only adds time. If fewer than 20 stars are found this way the
    full-resolution search is used instead (sparse fields, or stars too sharp to survive binning).
    """
    data = np.ascontiguousarray(image, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("detect_stars needs a 2D image; use a luminance image for color data")
    options = dict(
        max_stars=max_stars, threshold=threshold, min_area=min_area, max_elongation=max_elongation,
        max_concentration=max_concentration, saturation=saturation,
    )
    factor = bin_factor if bin_factor is not None else (2 if data.size >= _BIN_PIXELS else 1)
    if factor > 1:
        stars = _detect_binned(data, factor, options)
        if len(stars) >= _MIN_BINNED_STARS:
            return stars
    return _detect_full(data, options)


def _candidates(sub, rms, *, max_stars, threshold, min_area, max_elongation, max_concentration, saturation):
    """The brightest round, unsaturated objects of a background-subtracted image (level lowered as needed)."""
    for level in _THRESHOLDS if threshold is None else (threshold,):
        objs = sep.extract(sub, level, err=rms, minarea=min_area)
        # flags: 1 merged with a neighbour (sep's deblending is not repeatable), 2 truncated at the
        # edge, 4 overflow, 8 singular: none of them gives a clean center
        ok = ((objs["flag"] & 0x0F) == 0) & (objs["flux"] > 0)
        ok &= objs["a"] <= max_elongation * np.maximum(objs["b"], 1e-3)
        ok &= objs["peak"] <= max_concentration * objs["flux"]
        if saturation is not None:
            ok &= objs["peak"] < saturation
        objs = objs[ok]
        if len(objs) >= max_stars:
            break
    return objs[np.argsort(objs["flux"])[::-1][:max_stars]]


def _detect_full(data: np.ndarray, options: dict) -> np.ndarray:
    background = sep.Background(data, bw=64, bh=64, fw=3, fh=3)
    sub = data - background.back()
    objs = _candidates(sub, background.globalrms, **options)
    if len(objs) == 0:
        return np.empty((0, 3))
    sigma = float(np.clip(np.median(objs["a"]), 1.0, 4.0))
    x, y, flag = sep.winpos(sub, objs["x"], objs["y"], sigma)
    good = (flag == 0) & np.isfinite(x) & np.isfinite(y)
    good &= np.hypot(x - objs["x"], y - objs["y"]) < 2.0
    return np.column_stack([x[good], y[good], objs["flux"][good]])


def _detect_binned(data: np.ndarray, factor: int, options: dict) -> np.ndarray:
    h, w = data.shape
    # crop to a multiple of the factor: with a fractional ratio INTER_AREA splits a hot pixel over two
    # binned pixels, which then passes the concentration test
    crop = np.ascontiguousarray(data[: h // factor * factor, : w // factor * factor])
    small = cv2.resize(crop, (crop.shape[1] // factor, crop.shape[0] // factor), interpolation=cv2.INTER_AREA)
    scale_y = scale_x = float(factor)
    background = sep.Background(small, bw=max(8, 64 // factor), bh=max(8, 64 // factor), fw=3, fh=3)
    back = background.back()
    objs = _candidates(small - back, background.globalrms, **options)
    if len(objs) == 0:
        return np.empty((0, 3))
    sigma = float(np.clip(np.median(objs["a"]) * factor, 1.0, 4.0))
    half = int(math.ceil(4 * sigma)) + 3
    stars = []
    for obj in objs:
        guess_x, guess_y = (obj["x"] + 0.5) * scale_x - 0.5, (obj["y"] + 0.5) * scale_y - 0.5
        xi, yi = int(round(guess_x)), int(round(guess_y))
        if xi < half or yi < half or xi >= w - half or yi >= h - half:
            continue
        level = back[min(max(int(round(obj["y"])), 0), back.shape[0] - 1), min(max(int(round(obj["x"])), 0), back.shape[1] - 1)]
        window = data[yi - half:yi + half + 1, xi - half:xi + half + 1] - level
        local_x, local_y = guess_x - (xi - half), guess_y - (yi - half)
        x, y, flag = sep.winpos(window, np.array([local_x]), np.array([local_y]), sigma)
        if flag[0] or not (np.isfinite(x[0]) and np.isfinite(y[0])) or math.hypot(x[0] - local_x, y[0] - local_y) >= 2.0:
            continue
        stars.append((xi - half + x[0], yi - half + y[0], obj["flux"] * scale_x * scale_y))
    return np.array(stars).reshape(-1, 3)


def _apply(matrix: np.ndarray, xy: np.ndarray) -> np.ndarray:
    h = np.column_stack([xy, np.ones(len(xy))]) @ matrix.T
    return h[:, :2] / h[:, 2:3]


def _fit(model: str, src: np.ndarray, dst: np.ndarray, tolerance: float) -> np.ndarray:
    if model == "shift":
        matrix = np.eye(3)
        matrix[:2, 2] = np.median(dst - src, axis=0)
        return matrix
    threshold = tolerance / 2
    if model == "homography":
        matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    else:
        fit = cv2.estimateAffinePartial2D if model == "similarity" else cv2.estimateAffine2D
        affine, _ = fit(src, dst, method=cv2.RANSAC, ransacReprojThreshold=threshold)
        matrix = None if affine is None else np.vstack([affine, [0.0, 0.0, 1.0]])
    if matrix is None:
        raise RegistrationError(f"could not fit a {model} transform to the matched stars")
    return matrix


def estimate_registration(
    reference: np.ndarray,
    stars: np.ndarray,
    *,
    model: str = "similarity",
    tolerance: float = 2.0,
    control_points: int = 50,
    min_matches: int = 8,
) -> Registration:
    """Find the transform mapping `stars` onto `reference` (both from `detect_stars`).

    The brightest `control_points` stars give a first guess by triangle matching (any shift, rotation or
    scale); then all stars within `tolerance` pixels are paired and `model` is fitted to them.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    ref, frame = np.asarray(reference)[:, :2], np.asarray(stars)[:, :2]
    if len(ref) < 4 or len(frame) < 4:
        raise RegistrationError(f"need at least 4 stars in each image (reference {len(ref)}, frame {len(frame)})")
    try:
        guess, _ = astroalign.find_transform(frame[:control_points], ref[:control_points])
    except (astroalign.MaxIterError, ValueError) as error:
        raise RegistrationError("no consistent star pattern match found") from error

    matrix = np.asarray(guess.params, dtype=np.float64)
    tree = cKDTree(ref)
    for _ in range(4):
        dist, idx = tree.query(_apply(matrix, frame), distance_upper_bound=tolerance)
        paired = np.isfinite(dist)
        if paired.sum() < min_matches:
            raise RegistrationError(f"only {int(paired.sum())} stars matched (need {min_matches})")
        matrix = _fit(model, frame[paired], ref[idx[paired]], tolerance)

    dist, _ = tree.query(_apply(matrix, frame), distance_upper_bound=tolerance)
    paired = np.isfinite(dist)
    if paired.sum() < min_matches:
        raise RegistrationError(f"only {int(paired.sum())} stars matched (need {min_matches})")
    return Registration(matrix, int(paired.sum()), float(np.sqrt(np.mean(dist[paired] ** 2))), model)


def warp_image(
    image: np.ndarray,
    matrix: np.ndarray,
    *,
    shape: tuple[int, int] | None = None,
    interpolation: str = "lanczos",
    fill: float = float("nan"),
) -> np.ndarray:
    """Resample a mono (H, W) or planar (C, H, W) image into reference coordinates as float32.

    Output pixels whose interpolation footprint is not fully inside the source image (everything
    outside it plus the outer 1 to 4 source pixels, depending on `interpolation`) get `fill`, NaN by
    default so stacking can ignore them. The footprint is tested with a separate mask: a NaN border
    value inside the interpolation would spread NaN over the whole image (0 * NaN is NaN).
    """
    if interpolation not in _INTERPOLATION:
        raise ValueError(f"interpolation must be one of {tuple(_INTERPOLATION)}")
    image = np.asarray(image)
    planes = image if image.ndim == 3 else image[None]
    h, w = shape or planes.shape[-2:]
    invalid = _invalid_mask(planes.shape[-2:], matrix, (w, h), _FOOTPRINT[interpolation])
    out = np.empty((planes.shape[0], h, w), np.float32)
    for c in range(planes.shape[0]):
        out[c] = _resample(np.ascontiguousarray(planes[c], dtype=np.float32), matrix, (w, h), _INTERPOLATION[interpolation])
        out[c][invalid] = fill
    return out if image.ndim == 3 else out[0]


def _resample(src: np.ndarray, matrix: np.ndarray, size: tuple[int, int], flags: int) -> np.ndarray:
    kwargs = dict(flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    if not np.allclose(matrix[2], [0.0, 0.0, 1.0]):
        return cv2.warpPerspective(src, matrix, size, **kwargs)
    return cv2.warpAffine(src, matrix[:2], size, **kwargs)


def _invalid_mask(
    source_shape: tuple[int, int],
    matrix: np.ndarray,
    size: tuple[int, int],
    margin: int,
    *,
    top_edge: bool = True,
    bottom_edge: bool = True,
) -> np.ndarray:
    """Output pixels whose interpolation footprint is not fully inside the source (true edges only)."""
    inside = np.ones(source_shape, np.uint8)
    if margin:
        inside[:, :margin] = 0
        inside[:, -margin:] = 0
        if top_edge:
            inside[:margin] = 0
        if bottom_edge:
            inside[-margin:] = 0
    return _resample(inside, matrix, size, cv2.INTER_NEAREST) == 0


def _shift_y(dy: float) -> np.ndarray:
    matrix = np.eye(3)
    matrix[1, 2] = dy
    return matrix


def source_rows(
    matrix: np.ndarray, frame_shape: tuple[int, int], y0: int, y1: int, interpolation: str = "lanczos"
) -> tuple[int, int]:
    """Rows [start, stop) of the frame needed to compute output rows y0..y1 with `warp_rows`."""
    h, w = frame_shape
    corners = np.array([[0, y0], [w - 1, y0], [0, y1 - 1], [w - 1, y1 - 1]], dtype=float)
    ys = _apply(np.linalg.inv(matrix), corners)[:, 1]
    margin = _FOOTPRINT[interpolation] + 1
    start = max(0, int(math.floor(ys.min())) - margin)
    stop = min(h, int(math.ceil(ys.max())) + margin + 1)
    return start, max(start, stop)


def warp_rows(
    slab: np.ndarray,
    slab_y0: int,
    frame_shape: tuple[int, int],
    matrix: np.ndarray,
    y0: int,
    y1: int,
    *,
    interpolation: str = "lanczos",
    fill: float = float("nan"),
) -> np.ndarray:
    """Output rows y0..y1 of `warp_image(frame, matrix)`, computed from only a slab of the frame.

    `slab` holds frame rows slab_y0 .. slab_y0 + len(slab), which must cover `source_rows(...)`. The
    result equals the same rows of the full warp, so a large image can be warped strip by strip.
    """
    if interpolation not in _INTERPOLATION:
        raise ValueError(f"interpolation must be one of {tuple(_INTERPOLATION)}")
    h, w = frame_shape
    size = (w, y1 - y0)
    if len(slab) == 0:
        return np.full((y1 - y0, w), fill, np.float32)
    local = _shift_y(-y0) @ matrix @ _shift_y(slab_y0)
    invalid = _invalid_mask(
        slab.shape, local, size, _FOOTPRINT[interpolation],
        top_edge=slab_y0 == 0, bottom_edge=slab_y0 + len(slab) == h,
    )
    out = _resample(np.ascontiguousarray(slab, dtype=np.float32), local, size, _INTERPOLATION[interpolation])
    out[invalid] = fill
    return out
