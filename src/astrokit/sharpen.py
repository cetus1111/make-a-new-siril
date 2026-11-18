"""Sharpening of a finished (stacked) image by Richardson-Lucy deconvolution with a Gaussian point-spread function.

Every optical system and the atmosphere blur a point of light into a small blob, the point-spread function (PSF).
Deconvolution undoes the blur step by step: the estimate is blurred with the PSF, compared with the picture, and
corrected by the ratio. A stack has far less noise than a single frame, so it can be deconvolved much further.

- `sigma`: the width of the blur to undo (pixels, Gaussian). Too small does little, too large makes rings and noise.
- `iterations`: more iterations undo more of the blur and amplify more noise.
- `damping`: where the picture differs from the blurred estimate by less than a few noise levels the ratio is pulled
  towards 1 (the usual "damped Richardson-Lucy"), so the noise is not made into texture.
- `strength`: how much of the deconvolved picture is mixed into the original (1 = all).

Mono pictures and colour (3, H, W) cubes are handled plane by plane; NaN (no data) stays NaN.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np


class Cancelled(Exception):
    """Raised through the progress callback to stop."""


@dataclass
class SharpenSettings:
    sigma: float = 2.5
    iterations: int = 50
    damping: float = 1.0  # in noise levels (0: no damping)
    strength: float = 1.0


@dataclass
class SharpenResult:
    corrected: np.ndarray
    noise: list[float]  # per plane, of the input (the level the damping works at)


def _noise(plane: np.ndarray) -> float:
    """Noise of a picture from its second differences (robust against structure), in the picture's own units."""
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    response = cv2.filter2D(plane, cv2.CV_32F, mask)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2) / 6 * np.abs(response).mean())


def richardson_lucy(plane: np.ndarray, sigma: float, iterations: int, damping: float = 1.0, noise: float | None = None,
                    progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Deconvolve one finite 2D plane (float32) with a Gaussian PSF of width `sigma`."""
    low, high = float(plane.min()), float(plane.max())
    scale = max(high - low, 1e-12)
    observed = ((plane - low) / scale + 1e-4).astype(np.float32)  # positive and in 0..1: the ratio needs it
    level = (noise if noise is not None else _noise(plane)) / scale
    estimate = observed.copy()
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    threshold = max(damping * level, 1e-9)
    for step in range(iterations):
        predicted = blur(estimate)
        ratio = observed / np.maximum(predicted, 1e-6)
        if damping > 0:
            # damped: where the picture is within a few noise levels of the prediction, the correction fades out
            difference = observed - predicted
            weight = np.clip(np.abs(difference) / (3 * threshold), 0.0, 1.0) ** 2
            ratio = 1.0 + (ratio - 1.0) * weight
        estimate *= blur(ratio)  # a Gaussian PSF is its own mirror image
        if progress:
            progress(step + 1, iterations)
    return ((estimate - 1e-4) * scale + low).astype(np.float32)


def sharpen_image(image: np.ndarray, settings: SharpenSettings, progress: Callable[[int, int, int], None] | None = None) -> SharpenResult:
    """Sharpen a mono (H, W) or colour (C, H, W) image. `progress(plane, done, total)` may raise to cancel."""
    if settings.sigma <= 0 or settings.iterations < 1:
        raise ValueError("sigma must be positive and iterations at least 1")
    data = np.asarray(image, dtype=np.float32)
    planes = data[None] if data.ndim == 2 else data
    out = np.empty_like(planes)
    noises = []
    for c, plane in enumerate(planes):
        finite = np.isfinite(plane)
        if not finite.any():
            out[c] = plane
            noises.append(0.0)
            continue
        filled = np.where(finite, plane, float(np.median(plane[finite])))
        noise = _noise(filled)
        noises.append(noise)
        done = richardson_lucy(filled, settings.sigma, settings.iterations, settings.damping, noise,
                               progress=(lambda d, t, c=c: progress(c, d, t)) if progress else None)
        mixed = filled + settings.strength * (done - filled) if settings.strength != 1.0 else done
        out[c] = np.where(finite, mixed, np.nan)
    return SharpenResult(out[0] if data.ndim == 2 else out, noises)
