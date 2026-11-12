"""Display transforms for the viewer: statistics, stretches and an 8-bit preview pyramid (no Qt).

Images are mono (H, W) or planar RGB (3, H, W) with any numeric dtype; NaN pixels display as black.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit, prange

MODES = ("auto", "linear", "asinh")
SHADOWS_CLIP = -2.8
TARGET_BACKGROUND = 0.25
_SAMPLE_TARGET = 1_000_000
_MODE_IDS = {"linear": 0, "asinh": 1, "mtf": 2}


@dataclass(frozen=True)
class ChannelStats:
    minimum: float
    maximum: float
    median: float
    sigma: float  # 1.4826 * MAD: robust noise, insensitive to stars
    sample: np.ndarray  # finite values of a regular subsample, for percentiles and histograms

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.sample, q)) if self.sample.size else 0.0


@dataclass(frozen=True)
class Stats:
    channels: list[ChannelStats]
    combined: ChannelStats


def planes_of(image: np.ndarray) -> np.ndarray:
    """View an image as (C, H, W); only mono and 3-channel images are supported."""
    image = np.asarray(image)
    if image.ndim == 2:
        return image[None]
    if image.ndim == 3 and image.shape[0] == 3:
        return image
    raise ValueError(f"cannot display an image of shape {image.shape}: need (H, W) or (3, H, W)")


def _channel_stats(plane_minmax: tuple[float, float], sample: np.ndarray) -> ChannelStats:
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return ChannelStats(0.0, 0.0, 0.0, 0.0, sample)
    median = float(np.median(sample))
    return ChannelStats(plane_minmax[0], plane_minmax[1], median, float(1.4826 * np.median(np.abs(sample - median))), sample)


def image_stats(image: np.ndarray) -> Stats:
    planes = planes_of(image)
    step = max(1, int(math.sqrt(planes.shape[1] * planes.shape[2] / _SAMPLE_TARGET)))
    channels, samples = [], []
    for plane in planes:
        sample = np.ascontiguousarray(plane[::step, ::step], dtype=np.float32).ravel()
        if plane.dtype.kind == "f":
            finite = plane[np.isfinite(plane)] if not np.isfinite(plane).all() else plane
            bounds = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
        else:
            bounds = (float(plane.min()), float(plane.max()))
        channels.append(_channel_stats(bounds, sample))
        samples.append(sample)
    combined_bounds = (min(c.minimum for c in channels), max(c.maximum for c in channels))
    return Stats(channels, _channel_stats(combined_bounds, np.concatenate(samples)))


def _mtf_midtone(x: float, target: float = TARGET_BACKGROUND) -> float:
    """Midtone balance m with MTF(m, x) = target, where MTF(m, x) = (m - 1) x / ((2m - 1) x - m)."""
    if x <= 0.0 or x >= 1.0:
        return 0.5
    return (target - 1.0) * x / ((2.0 * target - 1.0) * x - target)


def _chosen(stats: Stats, linked: bool) -> list[ChannelStats]:
    return [stats.combined] * len(stats.channels) if linked else stats.channels


def _black_point(channel: ChannelStats) -> float:
    return max(channel.minimum, channel.median + SHADOWS_CLIP * channel.sigma)


def auto_stretch_params(stats: Stats, linked: bool = True, target: float = TARGET_BACKGROUND):
    """STF-style automatic stretch: clip the shadows at median - 2.8 sigma, then pick the midtone
    transfer function so that the median background lands at `target` brightness (default 25%)."""
    black, white, midtone = [], [], []
    for channel in _chosen(stats, linked):
        low = _black_point(channel)
        span = channel.maximum - low
        black.append(low)
        white.append(channel.maximum)
        midtone.append(_mtf_midtone((channel.median - low) / span, target) if span > 0 else 0.5)
    return np.array(black), np.array(white), np.array(midtone)


def default_range(stats: Stats, linked: bool = True, high_percentile: float = 99.9):
    """Black and white points for the linear and asinh modes: the auto black point and a high percentile."""
    black, white = [], []
    for channel in _chosen(stats, linked):
        black.append(_black_point(channel))
        white.append(max(channel.percentile(high_percentile), _black_point(channel) + 1e-12))
    return np.array(black), np.array(white)


@njit(parallel=True, cache=True)
def _stretch_plane(src, dst, black, white, param, mode):
    h, w = src.shape
    inverse = 1.0 / (white - black) if white > black else 0.0
    norm = math.asinh(param) if mode == 1 else 1.0
    for y in prange(h):
        for x in range(w):
            v = src[y, x]
            if v != v:
                dst[y, x] = 0
                continue
            t = (v - black) * inverse
            if t <= 0.0:
                out = 0.0
            elif t >= 1.0:
                out = 1.0
            elif mode == 0:
                out = t
            elif mode == 1:
                out = math.asinh(param * t) / norm
            else:
                out = (param - 1.0) * t / ((2.0 * param - 1.0) * t - param)
            dst[y, x] = np.uint8(out * 255.0 + 0.5)


def render(image, black, white, mode: str, param, *, flip: bool = False) -> np.ndarray:
    """Stretch to 8 bits: (H, W) uint8 for mono, (H, W, 3) for RGB. `param` is the asinh factor
    (mode 'asinh'), the per-channel midtone (mode 'mtf') or unused (mode 'linear')."""
    planes = planes_of(image)
    channels, height, width = planes.shape
    out = np.empty((height, width) if channels == 1 else (height, width, 3), np.uint8)
    black, white, param = (np.broadcast_to(np.asarray(a, dtype=float), (channels,)) for a in (black, white, param))
    for c in range(channels):
        _stretch_plane(planes[c], out if channels == 1 else out[:, :, c], black[c], white[c], param[c], _MODE_IDS[mode])
    return np.ascontiguousarray(out[::-1]) if flip else out


def stretch_unit(image, black, white, mode: str, param) -> np.ndarray:
    """The same stretch as `render`, but as float32 between 0 and 1 and in the image's own layout (mono (H, W) or
    planar (3, H, W), rows in array order): what an export needs to write the picture in 16 or 32 bits."""
    planes = planes_of(image)
    channels = planes.shape[0]
    black, white, param = (np.broadcast_to(np.asarray(a, dtype=float), (channels,)) for a in (black, white, param))
    out = np.empty(planes.shape, np.float32)
    for c in range(channels):
        plane = np.asarray(planes[c], dtype=np.float32)
        inverse = 1.0 / (white[c] - black[c]) if white[c] > black[c] else 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.clip((plane - np.float32(black[c])) * np.float32(inverse), 0.0, 1.0)
            if mode == "linear":
                value = t
            elif mode == "asinh":
                value = np.arcsinh(param[c] * t) / math.asinh(param[c])
            else:  # "mtf": the midtone transfer function
                value = (param[c] - 1.0) * t / ((2.0 * param[c] - 1.0) * t - param[c])
        out[c] = np.where(np.isfinite(plane), np.clip(value, 0.0, 1.0), 0.0)
    return out[0] if np.ndim(image) == 2 else out


def build_pyramid(image: np.ndarray, min_size: int = 64) -> list[np.ndarray]:
    """The 8-bit image followed by successive 2x area-averaged reductions, down to `min_size` pixels."""
    levels = [image]
    while min(levels[-1].shape[:2]) // 2 >= min_size:
        previous = levels[-1]
        levels.append(cv2.resize(previous, (previous.shape[1] // 2, previous.shape[0] // 2), interpolation=cv2.INTER_AREA))
    return levels


def histogram(stats: Stats, bins: int = 512, low_percentile: float = 0.01, high_percentile: float = 99.99):
    """Bin edges and per-channel counts over the central part of the value distribution."""
    low = stats.combined.percentile(low_percentile)
    high = stats.combined.percentile(high_percentile)
    if not high > low:
        high = low + 1.0
    counts = [np.histogram(c.sample, bins=bins, range=(low, high))[0] for c in stats.channels]
    return np.linspace(low, high, bins + 1), counts
