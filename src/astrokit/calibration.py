"""Master frame creation and light-frame calibration.

Frames are combined strip by strip straight from disk, so memory use is bounded by
`max_strip_bytes` instead of by the number of frames.

Calibrated = (light - dark) / flat. Use an exposure-matched master dark (it contains the bias);
the master flat is made from flats with the bias (or dark-flat) removed and normalized to mean 1.
Calibration is pixel-wise, so Bayer data can be calibrated before debayering.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from numba import njit, prange

from astrokit.io import expand_frames, frame_name, is_ser, read_fits, split_ref, write_fits
from astrokit.io.sources import open_reader, ser_header

METHODS = ("mean", "median", "sigma", "winsorized")
FLAT_FLOOR = 0.05
SIGMA_MIN_FRAMES = 10
_SCALE_KEYS = ("BZERO", "BSCALE", "BLANK")


def _strip_scaling(header: fits.Header) -> None:
    for key in _SCALE_KEYS:
        header.remove(key, ignore_missing=True)


_BITPIX_DTYPE = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


class _FrameReader:
    """Row-range access to one FITS image through plain file reads.

    Memory-mapping every frame at once makes memory grow with the number of frames, so only the
    requested rows are read. Tile-compressed frames cannot be sliced this way and are loaded whole.
    """

    def __init__(self, path: Path):
        self.path = path
        self._array = None
        self._ser = None
        self.bscale, self.bzero = 1.0, 0.0
        if is_ser(path):  # a frame of a SER video ('video.ser|12', see astrokit.io.sources)
            base, self._index = split_ref(path)
            if self._index is None:
                raise ValueError(f"{path.name}: a SER file has to be split into its frames first (expand_frames)")
            self._ser = open_reader(base)
            if not -len(self._ser) <= self._index < len(self._ser):
                raise ValueError(f"{path.name}: the SER file has only {len(self._ser)} frames")
            self.header = ser_header(self._ser, self._index)
            self.shape = tuple(self._ser.frame_shape)
            return
        with fits.open(path, memmap=False, do_not_scale_image_data=True) as hdul:
            for hdu in hdul:
                if isinstance(hdu, fits.CompImageHDU):
                    break
                if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)) and hdu.header.get("NAXIS", 0) >= 2:
                    self.header = hdu.header.copy()
                    self.shape = tuple(hdu.shape)
                    self._offset = hdu.fileinfo()["datLoc"]
                    self._dtype = np.dtype(_BITPIX_DTYPE[hdu.header["BITPIX"]])
                    self.bscale = float(hdu.header.get("BSCALE", 1.0))
                    self.bzero = float(hdu.header.get("BZERO", 0.0))
                    return
        img = read_fits(path)
        self._array, self.header = img.data, img.header
        self.shape = tuple(self._array.shape)

    def _read(self, f, plane: int, y: int, nrows: int, out: np.ndarray) -> None:
        h, w = self.shape[-2:]
        f.seek(self._offset + (plane * h + y) * w * self._dtype.itemsize)
        if f.readinto(out) != out.nbytes:
            raise ValueError(f"{self.path.name} is truncated")

    def rows_into(self, y0: int, y1: int, out: np.ndarray) -> None:
        """Write rows y0..y1 of every plane into `out`, a float32 array shaped (planes * (y1 - y0), W)."""
        w = self.shape[-1]
        if self._ser is not None:
            out[...] = self._ser.read_rows(self._index, y0, y1).reshape(-1, w)
        elif self._array is not None:
            out[...] = self._array[..., y0:y1, :].reshape(-1, w)
        else:
            lead = int(np.prod(self.shape[:-2], dtype=np.int64))
            raw = np.empty((lead, (y1 - y0) * w), self._dtype)
            with open(self.path, "rb") as f:
                for plane in range(lead):
                    self._read(f, plane, y0, y1 - y0, raw[plane])
            out[...] = raw.reshape(-1, w)
        if self.bscale != 1.0:
            out *= self.bscale
        if self.bzero != 0.0:
            out += self.bzero

    def level(self) -> float:
        """Mean of every 8th row (cheap estimate of the frame's brightness)."""
        h, w = self.shape[-2:]
        if self._ser is not None:
            return float(np.mean(self._ser.read_rows(self._index, 0, h)[..., ::8, :], dtype=np.float64))
        if self._array is not None:
            mean = float(np.mean(self._array[..., ::8, :], dtype=np.float64))
        else:
            lead = int(np.prod(self.shape[:-2], dtype=np.int64))
            row = np.empty(w, self._dtype)
            total = count = 0
            with open(self.path, "rb") as f:
                for plane in range(lead):
                    for y in range(0, h, 8):
                        self._read(f, plane, y, 1, row)
                        total += float(row.sum(dtype=np.float64))
                        count += w
            mean = total / count
        return mean * self.bscale + self.bzero


@njit(cache=True)
def _sort_median(a, m):
    """Sort a[:m] in place and return its median (insertion sort is fastest for the few frames used here)."""
    if m <= 32:
        for i in range(1, m):
            v = a[i]
            j = i - 1
            while j >= 0 and a[j] > v:
                a[j + 1] = a[j]
                j -= 1
            a[j + 1] = v
    else:
        a[:m].sort()
    mid = m // 2
    return a[mid] if m % 2 == 1 else 0.5 * (a[mid - 1] + a[mid])


@njit(cache=True)
def _spread(vals, keep, n, count, center, winsorized):
    """Standard deviation (ddof=1) of the kept values; winsorized: robust version (Huber, 1.5 sigma, x1.134)."""
    mean = 0.0
    for i in range(n):
        if keep[i]:
            mean += vals[i]
    mean /= count
    var = 0.0
    for i in range(n):
        if keep[i]:
            d = vals[i] - mean
            var += d * d
    sigma = math.sqrt(var / (count - 1))
    if not winsorized:
        return sigma
    for _ in range(50):
        lo = center - 1.5 * sigma
        hi = center + 1.5 * sigma
        wmean = 0.0
        for i in range(n):
            if keep[i]:
                wmean += min(max(vals[i], lo), hi)
        wmean /= count
        wvar = 0.0
        for i in range(n):
            if keep[i]:
                d = min(max(vals[i], lo), hi) - wmean
                wvar += d * d
        new_sigma = 1.134 * math.sqrt(wvar / (count - 1))
        done = abs(new_sigma - sigma) <= 0.0005 * sigma
        sigma = new_sigma
        if done:
            break
    return sigma


@njit(parallel=True, cache=True)
def _clip_mean(stack, low, high, iterations, winsorized):
    """Per pixel: iteratively reject values beyond low/high * sigma from the median, then average the rest."""
    n, h, w = stack.shape
    out = np.empty((h, w), np.float32)
    for y in prange(h):
        vals = np.empty(n, np.float64)
        keep = np.empty(n, np.bool_)
        tmp = np.empty(n, np.float64)
        for x in range(w):
            nv = 0
            for i in range(n):
                v = stack[i, y, x]
                if v == v:
                    vals[nv] = v
                    keep[nv] = True
                    nv += 1
            if nv == 0:
                out[y, x] = np.nan
                continue
            count = nv
            center = 0.0
            for _ in range(iterations):
                if count < 3:
                    break
                m = 0
                for i in range(nv):
                    if keep[i]:
                        tmp[m] = vals[i]
                        m += 1
                center = _sort_median(tmp, m)
                sigma = _spread(vals, keep, nv, count, center, winsorized)
                lo = center - low * sigma
                hi = center + high * sigma
                changed = False
                for i in range(nv):
                    if keep[i] and (vals[i] < lo or vals[i] > hi):
                        keep[i] = False
                        count -= 1
                        changed = True
                if not changed:
                    break
            if count == 0:
                out[y, x] = center
                continue
            total = 0.0
            for i in range(nv):
                if keep[i]:
                    total += vals[i]
            out[y, x] = total / count
    return out


@njit(parallel=True, cache=True)
def _sigma_clip_fast(stack, low, high, iterations):
    """Same result as `_clip_mean(..., winsorized=False)`, much faster.

    Fast path (no sorting): the first pass rejects nothing exactly when max - high*sigma <= median
    <= min + low*sigma, and "median >= L" is the same as "at most (n-1)//2 values are below L".
    Counting needs no sort, and the test is made conservative, so the path is only taken when
    nothing would be rejected. Otherwise the values are sorted once; rejected values are always the
    extremes of the sorted values, so the kept set is a window [lo, hi) that only shrinks, and its
    mean and variance come from prefix sums of shifted values.
    """
    n, h, w = stack.shape
    out = np.empty((h, w), np.float32)
    for y in prange(h):
        vals = np.empty(n, np.float64)
        s1 = np.empty(n + 1, np.float64)
        s2 = np.empty(n + 1, np.float64)
        for x in range(w):
            nv = 0
            for i in range(n):
                v = stack[i, y, x]
                if v == v:
                    vals[nv] = v
                    nv += 1
            if nv == 0:
                out[y, x] = np.nan
                continue
            if nv >= 3:
                kk = (nv - 1) // 2
                total = 0.0
                mn = vals[0]
                mx = vals[0]
                for i in range(nv):
                    v = vals[i]
                    total += v
                    mn = min(mn, v)
                    mx = max(mx, v)
                mean = total / nv
                ss = 0.0
                for i in range(nv):
                    d = vals[i] - mean
                    ss += d * d
                if ss == 0.0:
                    out[y, x] = mean
                    continue
                sigma0 = math.sqrt(ss / (nv - 1))
                margin = 1e-9 * (abs(mn) + abs(mx) + sigma0 + 1.0)
                lo_lim = mx - high * sigma0 + margin
                hi_lim = mn + low * sigma0 - margin
                below = 0
                above = 0
                for i in range(nv):
                    below += vals[i] < lo_lim
                    above += vals[i] > hi_lim
                if below <= kk and above <= kk:
                    out[y, x] = mean
                    continue
            shift = _sort_median(vals, nv)
            s1[0] = 0.0
            s2[0] = 0.0
            for i in range(nv):
                d = vals[i] - shift
                s1[i + 1] = s1[i] + d
                s2[i + 1] = s2[i] + d * d
            lo = 0
            hi = nv
            center = shift
            for _ in range(iterations):
                m = hi - lo
                if m < 3:
                    break
                mid = lo + m // 2
                center = vals[mid] if m % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])
                sum1 = s1[hi] - s1[lo]
                var = ((s2[hi] - s2[lo]) - sum1 * sum1 / m) / (m - 1)
                sigma = math.sqrt(var) if var > 0.0 else 0.0
                lo_thr = center - low * sigma
                hi_thr = center + high * sigma
                new_lo = lo
                while new_lo < hi and vals[new_lo] < lo_thr:
                    new_lo += 1
                new_hi = hi
                while new_hi > new_lo and vals[new_hi - 1] > hi_thr:
                    new_hi -= 1
                if new_lo == lo and new_hi == hi:
                    break
                lo = new_lo
                hi = new_hi
            m = hi - lo
            if m == 0:
                out[y, x] = center
            else:
                out[y, x] = shift + (s1[hi] - s1[lo]) / m
    return out


def _outlier_frames(levels: np.ndarray, kappa: float = 5.0, floor: float = 0.02) -> np.ndarray:
    """Flag frames whose brightness is far from the rest (e.g. an overexposed flat)."""
    if len(levels) < 3:
        return np.zeros(len(levels), bool)
    med = np.median(levels)
    scale = max(1.4826 * np.median(np.abs(levels - med)), floor * abs(med))
    return np.abs(levels - med) > kappa * scale


@dataclass
class MasterFrame:
    data: np.ndarray
    header: fits.Header
    used: list[Path]
    rejected: list[Path]
    method: str


def combine_frames(
    paths: Sequence[str | Path],
    *,
    method: str = "sigma",
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    iterations: int = 10,
    subtract: np.ndarray | None = None,
    normalize: bool = False,
    reject_outlier_frames: bool = True,
    max_strip_bytes: int = 256_000_000,
    workers: int | None = None,
    auto_winsorize: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
) -> MasterFrame:
    """Combine same-sized FITS frames into one float32 image.

    method: 'mean', 'median', 'sigma' or 'winsorized'. Both clipping methods iteratively reject values
    beyond sigma_low/sigma_high from the median. 'sigma' uses the plain standard deviation, which cannot
    flag a single large outlier among fewer than 10 frames; 'winsorized' estimates sigma robustly and can.
    auto_winsorize: with fewer than SIGMA_MIN_FRAMES frames 'sigma' is replaced by 'winsorized'
    (MasterFrame.method tells which one ran). Pass False for plain sigma clipping at any frame count.
    subtract: image removed from every frame first (e.g. master bias for flats).
    normalize: scale every frame to the same brightness after `subtract` (for flats).
    reject_outlier_frames: drop frames whose overall brightness is far from the others.
    workers: threads used to read and convert frames (default: one per CPU core, at most one per frame).
    progress: called as progress("combine", rows_done, total_rows) after every strip; an exception it
    raises (e.g. to cancel) aborts the combination and propagates.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if sigma_low < 1 or sigma_high < 1:
        raise ValueError("sigma_low and sigma_high must be >= 1")
    paths = expand_frames(paths)  # a SER file stands for all its frames
    if not paths:
        raise ValueError("no frames given")

    workers = max(1, min(len(paths), os.cpu_count() or 4) if workers is None else workers)
    with ThreadPoolExecutor(workers) as pool:
        readers = list(pool.map(_FrameReader, paths))
        shape = readers[0].shape
        for r in readers:
            if r.shape != shape:
                raise ValueError(f"{r.path.name} has shape {r.shape}, expected {shape}")
        if subtract is not None and subtract.shape != shape:
            raise ValueError(f"subtract image has shape {subtract.shape}, expected {shape}")

        levels = np.array(list(pool.map(_FrameReader.level, readers)))
        keep = ~_outlier_frames(levels) if reject_outlier_frames else np.ones(len(readers), bool)
        used = [r for r, k in zip(readers, keep) if k]
        n = len(used)
        effective = "winsorized" if method == "sigma" and auto_winsorize and n < SIGMA_MIN_FRAMES else method

        factors = np.ones(n)
        if normalize:
            net = levels[keep] - (float(np.mean(subtract, dtype=np.float64)) if subtract is not None else 0.0)
            factors = float(np.median(net)) / net

        h, w = shape[-2:]
        lead = int(np.prod(shape[:-2], dtype=np.int64))
        rows_per_strip = max(1, min(h, max_strip_bytes // (n * lead * w * 4)))
        buffer = np.empty(n * lead * rows_per_strip * w, np.float32)
        out = np.empty(shape, np.float32)
        for y0 in range(0, h, rows_per_strip):
            y1 = min(h, y0 + rows_per_strip)
            sub = None if subtract is None else subtract[..., y0:y1, :].reshape(-1, w)
            stack = buffer[: n * lead * (y1 - y0) * w].reshape(n, lead * (y1 - y0), w)

            def fill(i: int) -> None:
                part = stack[i]
                used[i].rows_into(y0, y1, part)
                if sub is not None:
                    part -= sub
                if factors[i] != 1.0:
                    part *= factors[i]

            list(pool.map(fill, range(n)))
            if effective == "mean":
                res = stack.mean(axis=0, dtype=np.float32)
            elif effective == "median":
                res = np.median(stack, axis=0)
            elif effective == "sigma":
                res = _sigma_clip_fast(stack, float(sigma_low), float(sigma_high), int(iterations))
            else:
                res = _clip_mean(stack, float(sigma_low), float(sigma_high), int(iterations), True)
            out[..., y0:y1, :] = res.reshape(shape[:-2] + (y1 - y0, w))
            if progress:
                progress("combine", y1, h)

    header = used[0].header.copy()
    _strip_scaling(header)
    header["NCOMBINE"] = (n, "number of frames combined")
    header["HISTORY"] = f"astrokit combine method={effective}"
    rejected = [r.path for r, k in zip(readers, keep) if not k]
    return MasterFrame(out, header, [r.path for r in used], rejected, effective)


def make_master_bias(paths: Sequence[str | Path], **kwargs) -> MasterFrame:
    return combine_frames(paths, **kwargs)


def make_master_dark(paths: Sequence[str | Path], **kwargs) -> MasterFrame:
    return combine_frames(paths, **kwargs)


def make_master_flat(
    paths: Sequence[str | Path],
    *,
    bias: np.ndarray | None = None,
    equalize_cfa: bool | None = None,
    **kwargs,
) -> MasterFrame:
    """Master flat normalized to mean 1; pixels below FLAT_FLOOR are set to 1 (left uncorrected).

    equalize_cfa: normalize each of the four pixel phases of a colour-camera mosaic (red, two greens,
    blue) to mean 1 on its own. The flat lamp's colour makes the red, green and blue pixels read
    differently; dividing by a flat that keeps that difference would rescale the colour channels of
    every light, not just remove vignetting and dust. None (default) does this when the frames carry a
    BAYERPAT header.
    """
    result = combine_frames(paths, subtract=bias, normalize=True, **kwargs)
    if equalize_cfa is None:
        equalize_cfa = bool(result.header.get("BAYERPAT")) and result.data.ndim == 2
    if equalize_cfa:
        if result.data.ndim != 2:
            raise ValueError("equalize_cfa needs a 2D mosaic")
        for py in (0, 1):
            for px in (0, 1):
                phase = result.data[py::2, px::2]
                level = float(phase.mean(dtype=np.float64))
                if level <= 0:
                    raise ValueError("master flat has a non-positive mean; was the bias/dark-flat subtracted correctly?")
                phase /= level
        result.header["HISTORY"] = "astrokit flat: each CFA phase normalized to mean 1"
    mean = float(result.data.mean(dtype=np.float64))
    if mean <= 0:
        raise ValueError("master flat has a non-positive mean; was the bias/dark-flat subtracted correctly?")
    result.data /= mean
    result.data[result.data < FLAT_FLOOR] = 1.0
    return result


def calibrate_frame(
    data: np.ndarray,
    *,
    dark: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    flat: np.ndarray | None = None,
) -> np.ndarray:
    """(data - dark) / flat as float32. `bias` is used only when no `dark` is given."""
    out = data.astype(np.float32)
    for name, ref in (("dark", dark), ("bias", None if dark is not None else bias), ("flat", flat)):
        if ref is not None and ref.shape != out.shape:
            raise ValueError(f"{name} has shape {ref.shape}, frame has {out.shape}")
    if dark is not None:
        out -= dark
    elif bias is not None:
        out -= bias
    if flat is not None:
        out /= flat
    return out


def calibrate_files(
    paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    dark: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    flat: np.ndarray | None = None,
    prefix: str = "cal_",
    progress: Callable[[int, int], None] | None = None,
) -> list[Path]:
    """Calibrate light frames one at a time and write float32 FITS files to `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    paths = expand_frames(paths)
    for i, p in enumerate(paths):
        img = read_fits(p)
        header = img.header.copy()
        _strip_scaling(header)
        header["HISTORY"] = "astrokit calibrated: (light - dark) / flat"
        dest = out_dir / f"{prefix}{frame_name(p)}.fits"
        write_fits(dest, calibrate_frame(img.data, dark=dark, bias=bias, flat=flat), header)
        written.append(dest)
        if progress:
            progress(i + 1, len(paths))
    return written
