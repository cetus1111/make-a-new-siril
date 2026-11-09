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


_FOOTPRINT = {"nearest": 0, "linear": 1, "cubic": 2, "lanczos": 4}
_THRESHOLDS = (80.0, 40.0, 20.0, 10.0, 5.0)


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
) -> np.ndarray:
    """Return an (N, 3) array of x, y, flux for the brightest round, unsaturated stars, brightest first.

    threshold: detection level in sigmas above the background. By default it starts high and is
    lowered (80, 40, 20, 10, 5) only until `max_stars` usable stars are found: extraction time grows
    quickly as the level drops (4.9 s at 5 sigma, 0.3 s at 40 sigma on a 6.5 MP M31 frame) and the
    brightest stars also give the most precise centers.
    max_concentration: reject objects whose peak pixel holds more than this fraction of their flux.
    A hot pixel holds all of it; even a badly undersampled star (FWHM 1.4 px) stays below 0.5.
    """
    data = np.ascontiguousarray(image, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("detect_stars needs a 2D image; use a luminance image for color data")
    background = sep.Background(data, bw=64, bh=64, fw=3, fh=3)
    sub = data - background.back()
    for level in _THRESHOLDS if threshold is None else (threshold,):
        objs = sep.extract(sub, level, err=background.globalrms, minarea=min_area)
        ok = ((objs["flag"] & 0x0E) == 0) & (objs["flux"] > 0)
        ok &= objs["a"] <= max_elongation * np.maximum(objs["b"], 1e-3)
        ok &= objs["peak"] <= max_concentration * objs["flux"]
        if saturation is not None:
            ok &= objs["peak"] < saturation
        objs = objs[ok]
        if len(objs) >= max_stars:
            break
    if len(objs) == 0:
        return np.empty((0, 3))
    objs = objs[np.argsort(objs["flux"])[::-1][:max_stars]]
    sigma = float(np.clip(np.median(objs["a"]), 1.0, 4.0))
    x, y, flag = sep.winpos(sub, objs["x"], objs["y"], sigma)
    good = (flag == 0) & np.isfinite(x) & np.isfinite(y)
    good &= np.hypot(x - objs["x"], y - objs["y"]) < 2.0
    return np.column_stack([x[good], y[good], objs["flux"][good]])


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
    perspective = not np.allclose(matrix[2], [0.0, 0.0, 1.0])

    def resample(src: np.ndarray, flags: int) -> np.ndarray:
        kwargs = dict(flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        if perspective:
            return cv2.warpPerspective(src, matrix, (w, h), **kwargs)
        return cv2.warpAffine(src, matrix[:2], (w, h), **kwargs)

    margin = _FOOTPRINT[interpolation]
    inside = np.ones(planes.shape[-2:], np.uint8)
    if margin:
        inside[:margin], inside[-margin:], inside[:, :margin], inside[:, -margin:] = 0, 0, 0, 0
    invalid = resample(inside, cv2.INTER_NEAREST) == 0

    out = np.empty((planes.shape[0], h, w), np.float32)
    for c in range(planes.shape[0]):
        out[c] = resample(np.ascontiguousarray(planes[c], dtype=np.float32), _INTERPOLATION[interpolation])
        out[c][invalid] = fill
    return out if image.ndim == 3 else out[0]
