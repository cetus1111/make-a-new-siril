"""Final stacking of mono light frames: calibrate, register, normalize, reject outliers, average.

Two passes keep memory bounded regardless of the number of frames and no registered frames are
written to disk:

1. Each frame is read once (one at a time per worker): calibrated, searched for stars and measured
   (background level and noise). A reference is chosen and every frame's transform to it is estimated.
2. The output is built in horizontal strips. For each strip, every frame contributes only the rows it
   needs: they are read, calibrated, normalized, warped into the reference geometry and stacked per
   pixel with the clipping kernels from `astrokit.calibration`, which skip NaN (pixels a frame does
   not cover).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrokit.calibration import (
    METHODS,
    SIGMA_MIN_FRAMES,
    _clip_mean,
    _FrameReader,
    _sigma_clip_fast,
    _strip_scaling,
)
from astrokit.registration import (
    INTERPOLATIONS,
    MODELS,
    Registration,
    RegistrationError,
    detect_stars,
    estimate_registration,
    source_rows,
    warp_rows,
)

MIN_STARS = 10
_ANALYSIS_WORKERS = 4


@dataclass
class StackResult:
    data: np.ndarray
    coverage: np.ndarray
    header: fits.Header
    method: str
    reference: int
    used: list[Path]
    registrations: list[Registration]
    failed: list[tuple[Path, str]]


def _background_stats(image: np.ndarray) -> tuple[float, float]:
    """Background level and noise from a subsample: mean and std of the values within 3 robust sigmas.

    A median or MAD of integer data moves in whole ADU steps (a 7% noise error at sigma 14 ADU, a
    whole-ADU level error), so they only select the core; stars fall outside it. The estimates carry
    a small constant bias that cancels because frames are only compared with each other.
    """
    sample = image[::4, ::4].ravel()
    center = float(np.median(sample))
    spread = float(1.4826 * np.median(np.abs(sample - center)))
    core = sample[np.abs(sample - center) <= 3 * max(spread, 1e-6)]
    return float(core.mean(dtype=np.float64)), float(core.std(dtype=np.float64))


def stack_lights(
    paths: Sequence[str | Path],
    *,
    dark: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    flat: np.ndarray | None = None,
    reference: int | None = None,
    model: str = "similarity",
    interpolation: str = "lanczos",
    method: str = "sigma",
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    iterations: int = 10,
    normalize: bool = True,
    auto_winsorize: bool = True,
    max_stars: int = 200,
    max_strip_bytes: int = 256_000_000,
    workers: int | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> StackResult:
    """Stack mono light frames (2D FITS) into the geometry of a reference frame.

    dark/bias/flat: master frames applied as `(frame - dark) / flat` (bias only if no dark).
    reference: index of the reference frame; default is the middle one among frames with enough stars.
    normalize: match every frame's background level and noise to the reference (additive plus scaling)
    before rejection; without it a slowly changing sky level makes clipping reject values systematically.
    method / sigma_low / sigma_high / iterations / auto_winsorize: as in `combine_frames`.
    Frames whose stars cannot be matched are skipped and listed in `StackResult.failed`.
    Pixels no frame covers are NaN; `coverage` counts the frames averaged at each pixel.
    progress: called as progress("analyze" | "stack", done, total); an exception it raises (e.g. to
    cancel) aborts the stack and propagates, after at most a few frames still being analysed.
    workers: threads for reading and warping; star detection uses at most 4 at a time (it needs
    several hundred MB per frame at 26 MP), so pass workers=1 on a low-memory machine.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("no frames given")
    workers = max(1, min(len(paths), os.cpu_count() or 4) if workers is None else workers)

    readers = [_FrameReader(p) for p in paths]
    shape = readers[0].shape
    if len(shape) != 2:
        raise ValueError("stack_lights handles mono (2D) frames only")
    for r in readers:
        if r.shape != shape:
            raise ValueError(f"{r.path.name} has shape {r.shape}, expected {shape}")
    for name, master in (("dark", dark), ("bias", bias), ("flat", flat)):
        if master is not None and master.shape != shape:
            raise ValueError(f"{name} has shape {master.shape}, frames have {shape}")
    h, w = shape

    def calibrate(data: np.ndarray, y0: int, y1: int) -> None:
        if dark is not None:
            data -= dark[y0:y1]
        elif bias is not None:
            data -= bias[y0:y1]
        if flat is not None:
            data /= flat[y0:y1]

    def analyze(i: int):
        try:
            data = np.empty((h, w), np.float32)
            readers[i].rows_into(0, h, data)
        except (ValueError, OSError) as error:
            return None, 0.0, 0.0, str(error)
        calibrate(data, 0, h)
        location, scale = _background_stats(data)
        return detect_stars(data, max_stars=max_stars), location, scale, ""

    failed: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(min(workers, _ANALYSIS_WORKERS)) as pool:
        futures = [pool.submit(analyze, i) for i in range(len(paths))]
        analysis = []
        try:
            for i, future in enumerate(futures):
                analysis.append(future.result())
                if progress:
                    progress("analyze", i + 1, len(paths))
        except BaseException:
            # a raising progress callback means "cancel": drop the queued frames instead of analysing them
            for future in futures:
                future.cancel()
            raise

    candidates = [i for i, a in enumerate(analysis) if a[0] is not None and len(a[0]) >= MIN_STARS]
    if reference is None:
        if not candidates:
            raise RegistrationError(f"no frame has at least {MIN_STARS} usable stars")
        reference = candidates[len(candidates) // 2]
    elif not 0 <= reference < len(paths) or reference not in candidates:
        raise RegistrationError(f"reference frame {reference} is unreadable or has fewer than {MIN_STARS} stars")
    ref_stars, ref_location, ref_scale, _ = analysis[reference]

    registrations: dict[int, Registration] = {}
    for i, (stars, _, _, message) in enumerate(analysis):
        if i == reference:
            registrations[i] = Registration(np.eye(3), len(ref_stars), 0.0, model)
        elif i not in candidates:
            failed.append((paths[i], message or f"only {0 if stars is None else len(stars)} usable stars"))
        else:
            try:
                registrations[i] = estimate_registration(ref_stars, stars, model=model)
            except RegistrationError as error:
                failed.append((paths[i], str(error)))

    used = sorted(registrations)
    n = len(used)
    effective = "winsorized" if method == "sigma" and auto_winsorize and n < SIGMA_MIN_FRAMES else method
    offsets = [(analysis[i][1], analysis[i][2]) for i in used]
    gains = [ref_scale / s if normalize and s > 0 else 1.0 for _, s in offsets]

    rows_per_strip = max(1, min(h, max_strip_bytes // (n * w * 4)))
    buffer = np.empty(n * rows_per_strip * w, np.float32)
    out = np.empty(shape, np.float32)
    coverage = np.empty(shape, np.uint16)
    with ThreadPoolExecutor(workers) as pool:
        for y0 in range(0, h, rows_per_strip):
            y1 = min(h, y0 + rows_per_strip)
            stack = buffer[: n * (y1 - y0) * w].reshape(n, y1 - y0, w)

            def fill(k: int) -> None:
                i = used[k]
                matrix = None if i == reference else registrations[i].matrix
                start, stop = (y0, y1) if matrix is None else source_rows(matrix, shape, y0, y1, interpolation)
                slab = np.empty((stop - start, w), np.float32)
                if len(slab):
                    readers[i].rows_into(start, stop, slab)
                    calibrate(slab, start, stop)
                    if normalize:
                        slab -= offsets[k][0]
                        slab *= gains[k]
                        slab += ref_location
                if matrix is None:
                    stack[k] = slab
                else:
                    stack[k] = warp_rows(slab, start, shape, matrix, y0, y1, interpolation=interpolation)

            list(pool.map(fill, range(n)))
            if effective == "sigma":
                res = _sigma_clip_fast(stack, float(sigma_low), float(sigma_high), int(iterations))
            elif effective == "winsorized":
                res = _clip_mean(stack, float(sigma_low), float(sigma_high), int(iterations), True)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res = np.nanmean(stack, axis=0) if effective == "mean" else np.nanmedian(stack, axis=0)
            out[y0:y1] = res
            coverage[y0:y1] = np.count_nonzero(~np.isnan(stack), axis=0)
            if progress:
                progress("stack", y1, h)

    header = readers[reference].header.copy()
    _strip_scaling(header)
    header["NCOMBINE"] = (n, "number of frames combined")
    header["HISTORY"] = (
        f"astrokit stack method={effective} frames={n}/{len(paths)} registration={model} "
        f"interpolation={interpolation} normalize={normalize}"
    )
    return StackResult(out, coverage, header, effective, reference, [paths[i] for i in used],
                       [registrations[i] for i in used], failed)
