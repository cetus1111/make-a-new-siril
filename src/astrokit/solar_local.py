"""Multi-point alignment for solar frames: the shift is measured at many small places instead of once for the whole frame.

The air above the telescope bends the picture differently in different parts of the frame, so after the frames have been
moved as a whole a part of the surface may still lie 5 pixels to the left in one frame and 2 to the right in another. Here
the frame is divided into overlapping squares ("alignment points", as in AutoStakkert) and each is compared with the same
square of a reference picture (the global stack): phase correlation of band-passed patches, all patches of a frame in
one batch. The shifts of the squares are filled in where a square has too little detail, smoothed, and spread over the
frame as a smooth field that the frame is warped by. The frames can also be chosen per square: only the sharpest ones
of every square count there (lucky imaging).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import scipy.fft as sfft
from numpy.lib.stride_tricks import sliding_window_view

_MIN_CONFIDENCE = 6.0  # correlation peak of a patch in units of the surface's standard deviation
_MIN_DETAIL = 3.0  # a reference patch needs this many times the noise (in variance) to be used
_OUTLIER = 3.0  # pixels: a shift this far from the median of its neighbours is not believed


@dataclass
class Measurement:
    shifts: np.ndarray  # (N, 2) dx, dy in pixels: content at x in the frame lies at x + shift in the reference
    confidence: np.ndarray  # (N,) correlation peak in standard deviations
    quality: np.ndarray  # (N,) detail energy of the frame's patch (higher is sharper)


class LocalAligner:
    """Measures patch shifts of pictures (in the canvas geometry of the reference) against a reference picture."""

    def __init__(self, correlator, canvas: tuple[int, int], box: int = 64, search: float = 12.0, noise_band: float = 0.0):
        self.correlator = correlator
        self.factor = correlator.factor
        f = self.factor
        self.b = max(8, (box // f) // 2 * 2)  # patch side in the binned picture (even)
        self.step_b = self.b // 2  # patches overlap by half
        self.step = self.step_b * f  # spacing in full-resolution pixels
        self.canvas = canvas
        hb, wb = canvas[0] // f, canvas[1] // f
        self.ny, self.nx = math.ceil(hb / self.step_b), math.ceil(wb / self.step_b)
        centres_y = (np.arange(self.ny) + 0.5) * self.step_b
        centres_x = (np.arange(self.nx) + 0.5) * self.step_b
        self._y0 = np.round(centres_y).astype(int) - self.b // 2 + self.b
        self._x0 = np.round(centres_x).astype(int) - self.b // 2 + self.b
        self.search = max(2, min(math.ceil(search / f), self.b // 2 - 2))
        self.window = np.outer(np.hanning(self.b), np.hanning(self.b)).astype(np.float32)
        freq = sfft.fftfreq(self.b).astype(np.float32)
        self.lowpass = np.exp(-(freq[:, None] ** 2 + freq[None, :] ** 2) / (2 * 0.15 ** 2)).astype(np.float32)
        self.noise_band = noise_band
        self._ref_spec: np.ndarray | None = None
        self.reference_ok = np.ones((self.ny, self.nx), bool)

    @property
    def count(self) -> int:
        return self.ny * self.nx

    def _patches(self, luma: np.ndarray) -> np.ndarray:
        band = self.correlator.band(luma)
        padded = cv2.copyMakeBorder(band, self.b, self.b, self.b, self.b, cv2.BORDER_REFLECT)
        view = sliding_window_view(padded, (self.b, self.b))
        return view[self._y0[:, None], self._x0[None, :]].reshape(-1, self.b, self.b)

    def _spectra(self, patches: np.ndarray) -> np.ndarray:
        centred = patches - patches.mean(axis=(1, 2), keepdims=True)
        return sfft.fft2(centred * self.window, axes=(1, 2))

    def set_reference(self, luma: np.ndarray) -> None:
        patches = self._patches(luma)
        self._ref_spec = self._spectra(patches)
        variance = patches.var(axis=(1, 2))
        self.reference_ok = (variance > _MIN_DETAIL * self.noise_band ** 2).reshape(self.ny, self.nx)

    def measure(self, luma: np.ndarray) -> Measurement:
        patches = self._patches(luma)
        quality = patches.var(axis=(1, 2))
        cross = self._ref_spec * np.conj(self._spectra(patches))
        magnitude = np.abs(cross)
        cross /= magnitude + 0.05 * magnitude.mean(axis=(1, 2), keepdims=True) + 1e-20
        cross *= self.lowpass
        surface = sfft.fftshift(sfft.ifft2(cross, axes=(1, 2)).real, axes=(1, 2))
        spread = surface.reshape(len(surface), -1).std(axis=1)
        mean = surface.reshape(len(surface), -1).mean(axis=1)
        c, s = self.b // 2, self.search
        crop = surface[:, c - s:c + s + 1, c - s:c + s + 1]
        side = 2 * s + 1
        flat = crop.reshape(len(crop), -1)
        peak = flat.argmax(axis=1)
        py, px = peak // side, peak % side
        rows = np.arange(len(crop))
        top = crop[rows, py, px]
        confidence = np.where(spread > 0, (top - mean) / np.maximum(spread, 1e-20), 0.0)
        dx = px + _subpixel(crop, rows, py, px, axis=2, size=side)
        dy = py + _subpixel(crop, rows, py, px, axis=1, size=side)
        shifts = np.column_stack([dx - s, dy - s]) * self.factor
        return Measurement(shifts.astype(np.float32), confidence.astype(np.float32), quality.astype(np.float32))

    # -- from patches to a field over the frame ------------------------------------------------------------------

    def reliable(self, measurement: Measurement) -> np.ndarray:
        """Which patch shifts are believed: enough detail in the reference, a clear peak, no outlier among the neighbours."""
        ok = (measurement.confidence >= _MIN_CONFIDENCE).reshape(self.ny, self.nx) & self.reference_ok
        shifts = measurement.shifts.reshape(self.ny, self.nx, 2)
        if ok.sum() >= 9:
            for axis in range(2):
                values = np.where(ok, shifts[..., axis], np.nan)
                padded = np.pad(values, 1, constant_values=np.nan)
                around = np.stack([padded[dy:dy + self.ny, dx:dx + self.nx] for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)])
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    median = np.nanmedian(around, axis=0)
                far = np.isfinite(median) & (np.abs(shifts[..., axis] - median) > _OUTLIER * self.factor)
                ok &= ~far
        return ok

    def dense(self, values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        """(ny, nx[, k]) values at the patch centres as a smooth (H, W[, k]) picture; gaps are filled from their neighbours."""
        vals = np.ascontiguousarray(values, dtype=np.float32)
        if valid is not None:
            vals = _fill(vals, valid)
            vals = cv2.GaussianBlur(vals, (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)
        h, w = self.canvas
        grown = cv2.resize(vals, (self.nx * self.step, self.ny * self.step), interpolation=cv2.INTER_LINEAR)
        return grown[:h, :w]


def _subpixel(crop: np.ndarray, rows: np.ndarray, py: np.ndarray, px: np.ndarray, axis: int, size: int) -> np.ndarray:
    """Where the peak of a patch's correlation surface really lies, relative to its highest sample (-0.5..0.5)."""
    inside = (py > 0) & (py < size - 1) if axis == 1 else (px > 0) & (px < size - 1)
    step_y, step_x = (1, 0) if axis == 1 else (0, 1)
    py_, px_ = np.where(inside, py, 1), np.where(inside, px, 1)
    left = crop[rows, py_ - step_y, px_ - step_x]
    centre = crop[rows, py_, px_]
    right = crop[rows, py_ + step_y, px_ + step_x]
    clean = (left > 0) & (centre > 0) & (right > 0)
    a, b, c = (np.log(np.where(clean, v, 1.0)) for v in (left, centre, right))  # a Gaussian peak: its logarithm is a parabola
    a, b, c = np.where(clean, a, left), np.where(clean, b, centre), np.where(clean, c, right)
    denominator = a - 2 * b + c
    offset = np.where(denominator != 0, 0.5 * (a - c) / np.where(denominator != 0, denominator, 1.0), 0.0)
    return np.where(inside, np.clip(offset, -0.5, 0.5), 0.0)


def _fill(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace the entries that are not valid by the average of the valid ones around them (ring after ring)."""
    vals = values.copy()
    known = valid.copy()
    if not known.any():
        return np.zeros_like(vals)
    while not known.all():
        weight = cv2.blur(known.astype(np.float32), (3, 3), borderType=cv2.BORDER_CONSTANT)
        total = cv2.blur(vals * known[..., None] if vals.ndim == 3 else vals * known, (3, 3), borderType=cv2.BORDER_CONSTANT)
        new = (weight > 1e-6) & ~known
        if not new.any():
            break
        average = total / np.maximum(weight, 1e-6)[..., None] if vals.ndim == 3 else total / np.maximum(weight, 1e-6)
        vals[new] = average[new]
        known |= new
    return vals


def select_best(quality: np.ndarray, usable: np.ndarray, keep: int) -> np.ndarray:
    """(frames, patches) -> which frames count at which patch: the `keep` percent sharpest of every patch.

    Where a patch has no reliable shift (`usable` false) the frame is neither chosen nor rejected by its sharpness; the
    caller treats it as it likes. Returns a boolean array.
    """
    if keep >= 100:
        return np.ones_like(usable, bool)
    count = quality.shape[0]
    wanted = max(1, int(math.ceil(count * keep / 100)))
    ranking = np.where(usable, quality, -np.inf)
    threshold = -np.sort(-ranking, axis=0)[min(wanted, count) - 1]
    return ranking >= threshold[None, :]
