"""Noise reduction of a linear image: an AI model (GraXpert's) or a classic wavelet filter.

"ai": `astrokit.ai_denoise` runs a denoising network over the image in overlapping 256 x 256 tiles. It keeps stars
and faint structure very well and needs a model file and onnxruntime; on the CPU it takes about a second per tile.

"wavelet": the image is split into detail layers of growing size with the "a trous" (with holes) algorithm and the
B3-spline kernel (the same transform astronomers know from multiscale noise reduction). The noise is measured on the
finest layer; in every layer the coefficients that the noise alone could have made are removed or faded out ("firm"
shrinkage: nothing below a threshold, a fade up to twice the threshold), while the large coefficients of stars and
structure stay as they are. On a synthetic star field this kept star peaks at 96 % where a soft threshold left 82 %,
with less noise left as well. It needs nothing extra and takes about a second for a 6 MP plane.

`strength` (0 to 1) says how much of the result is used: 1 is the full effect, 0.5 averages result and original.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from astrokit.ai_denoise import estimate_noise

METHODS = ("ai", "wavelet")
OVERLAPS = (16, 32, 64)
_LAYERS = 4
# standard deviation of each a-trous (B3 spline) detail layer for unit white noise
_LAYER_SIGMA = (0.8908, 0.2007, 0.0856, 0.0413)
_THRESHOLD = (3.0, 2.5, 2.0, 1.5)  # in noise sigmas of the layer: the finer the layer, the more noise it holds


@dataclass
class DenoiseSettings:
    method: str = "ai"
    strength: float = 1.0
    ai_model: str = ""  # "ai" only: the model file; empty = find GraXpert's
    overlap: int = 32  # "ai" only: how much the 256-pixel tiles overlap

    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose from {METHODS}")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength must be between 0 and 1")
        if not 8 <= self.overlap <= 128:
            raise ValueError("overlap must be between 8 and 128 pixels")


@dataclass
class DenoiseResult:
    corrected: np.ndarray
    noise_before: list[float] = field(default_factory=list)  # per channel, from neighbouring-pixel differences
    noise_after: list[float] = field(default_factory=list)


def _kernel(layer: int) -> np.ndarray:
    """The B3-spline kernel with 2**layer - 1 zeros between its taps."""
    base = np.array([1, 4, 6, 4, 1], np.float32) / 16.0
    step = 2**layer
    kernel = np.zeros(4 * step + 1, np.float32)
    kernel[::step] = base
    return kernel


def wavelet_denoise_plane(plane: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """The wavelet filter on one (H, W) plane (NaN pixels are left as they are)."""
    finite = np.isfinite(plane)
    if not finite.any():
        return plane.copy()
    filled = np.where(finite, plane, np.float32(np.median(plane[finite]))).astype(np.float32)
    smooth = filled
    details = []
    for layer in range(_LAYERS):
        kernel = _kernel(layer)
        blurred = cv2.sepFilter2D(smooth, -1, kernel, kernel, borderType=cv2.BORDER_REFLECT_101)
        details.append(smooth - blurred)
        smooth = blurred
    sigma = 1.4826 * float(np.median(np.abs(details[0] - np.median(details[0])))) / _LAYER_SIGMA[0]
    result = smooth.copy()
    for layer, detail in enumerate(details):
        threshold = np.float32(_THRESHOLD[layer] * _LAYER_SIGMA[layer] * sigma)
        # "firm" shrinkage: nothing below the threshold, a fade up to twice the threshold, the coefficient itself beyond
        result += detail * np.clip((np.abs(detail) - threshold) / max(float(threshold), 1e-12), 0.0, 1.0)
    if strength < 1.0:
        result = strength * result + (1.0 - strength) * filled
    return np.where(finite, result, np.nan).astype(np.float32)


def denoise_image(
    image: np.ndarray,
    settings: DenoiseSettings | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> DenoiseResult:
    """Reduce the noise of a mono (H, W) or colour (C, H, W) image with the chosen method."""
    settings = settings or DenoiseSettings()
    settings.validate()
    data = np.asarray(image, dtype=np.float32)
    if data.ndim not in (2, 3):
        raise ValueError("image must be 2D (H, W) or 3D (channels, H, W)")
    planes = data[None] if data.ndim == 2 else data
    report = progress or (lambda *_: None)
    before = [estimate_noise(p) for p in planes]
    if settings.method == "ai":
        from astrokit.ai_denoise import denoise

        corrected = denoise(data, settings.ai_model or None, settings.strength, progress=report,
                            should_cancel=should_cancel, overlap=settings.overlap)
        out = corrected[None] if corrected.ndim == 2 else corrected
    else:
        out = np.empty_like(planes)
        for index, plane in enumerate(planes):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            report("denoise", index, len(planes))
            out[index] = wavelet_denoise_plane(plane, settings.strength)
        report("denoise", len(planes), len(planes))
    after = [estimate_noise(p) for p in out]
    return DenoiseResult(out[0] if data.ndim == 2 else out, before, after)
