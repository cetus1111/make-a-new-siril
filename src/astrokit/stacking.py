"""Registration and stacking of mono frames: calibrate, register, normalize, reject outliers, average.

Three entry points share the same building blocks:

- `stack_lights`: everything at once. Memory stays bounded and no registered frames are written.
  Pass 1 reads each frame once (calibrated, searched for stars, measured) and estimates every
  transform to a reference; pass 2 builds the output in horizontal strips, each frame contributing
  only the rows it needs (read, calibrated, normalized, warped).
- `register_files`: pass 1 plus writing every frame warped into the reference geometry (NaN where a
  frame does not cover), for step-by-step work.
- `stack_aligned`: stacks frames that are already aligned (for instance the output of `register_files`).

The clipping kernels from `astrokit.calibration` skip NaN, so pixels a frame does not cover are ignored.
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
from astrokit.io import write_fits
from astrokit.registration import (
    INTERPOLATIONS,
    MODELS,
    Registration,
    RegistrationError,
    detect_stars,
    estimate_registration,
    source_rows,
    warp_image,
    warp_rows,
)

MIN_STARS = 10
_ANALYSIS_WORKERS = 4
_WRITE_WORKERS = 3
Progress = Callable[[str, int, int], None]


def _record_exposure(header: fits.Header, readers, used: Sequence[int]) -> None:
    """Describe the stack in its header: frame count, and total exposure when every frame states one.

    The header is copied from the reference frame, so its EXPTIME would otherwise claim a single frame's
    exposure for an image that holds many. Without an exposure in every frame the keyword is left out
    rather than misreported.
    """
    header["STACKCNT"] = (len(used), "number of frames in the stack")
    exposures = []
    for i in used:
        value = readers[i].header.get("EXPTIME", readers[i].header.get("EXPOSURE"))
        try:
            exposures.append(float(value))
        except (TypeError, ValueError):
            exposures = []
            break
    for key in ("EXPTIME", "EXPOSURE", "LIVETIME"):
        header.remove(key, ignore_missing=True)
    if exposures:
        total = float(sum(exposures))
        header["EXPTIME"] = (total, "[s] total exposure of the stacked frames")
        header["LIVETIME"] = (total, "[s] total exposure of the stacked frames")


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


@dataclass
class RegisterResult:
    outputs: list[Path]  # the aligned frames written, in input order
    reference: int  # index into the input list
    reference_output: Path  # the aligned copy of the reference frame
    registrations: list[Registration]
    failed: list[tuple[Path, str]]


def _background_stats(image: np.ndarray) -> tuple[float, float]:
    """Background level and noise from a subsample: mean and std of the values within 3 robust sigmas.

    A median or MAD of integer data moves in whole ADU steps (a 7% noise error at sigma 14 ADU, a
    whole-ADU level error), so they only select the core; stars fall outside it. The estimates carry
    a small constant bias that cancels because frames are only compared with each other. NaN is ignored.
    """
    sample = image[::4, ::4].ravel()
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 0.0
    center = float(np.median(sample))
    spread = float(1.4826 * np.median(np.abs(sample - center)))
    core = sample[np.abs(sample - center) <= 3 * max(spread, 1e-6)]
    return float(core.mean(dtype=np.float64)), float(core.std(dtype=np.float64))


def _check_options(method: str, model: str | None, interpolation: str | None) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if model is not None and model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if interpolation is not None and interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")


def _open_frames(paths: Sequence[str | Path], who: str, workers: int | None):
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("no frames given")
    workers = max(1, min(len(paths), os.cpu_count() or 4) if workers is None else workers)
    readers = [_FrameReader(p) for p in paths]
    shape = readers[0].shape
    if len(shape) != 2:
        raise ValueError(f"{who} handles mono (2D) frames only")
    for r in readers:
        if r.shape != shape:
            raise ValueError(f"{r.path.name} has shape {r.shape}, expected {shape}")
    return paths, readers, shape, workers


def _calibrator(shape, dark, bias, flat) -> Callable[[np.ndarray, int, int], None]:
    for name, master in (("dark", dark), ("bias", bias), ("flat", flat)):
        if master is not None and master.shape != shape:
            raise ValueError(f"{name} has shape {master.shape}, frames have {shape}")

    def calibrate(data: np.ndarray, y0: int, y1: int) -> None:
        if dark is not None:
            data -= dark[y0:y1]
        elif bias is not None:
            data -= bias[y0:y1]
        if flat is not None:
            data /= flat[y0:y1]

    return calibrate


def _analyze_frames(readers, calibrate, *, workers: int, max_stars: int, detect: bool, progress: Progress | None):
    """Pass 1: per frame (stars | None, background level, noise, error message), calibrated before measuring."""
    h, w = readers[0].shape

    def analyze(i: int):
        try:
            data = np.empty((h, w), np.float32)
            readers[i].rows_into(0, h, data)
        except (ValueError, OSError) as error:
            return None, 0.0, 0.0, str(error)
        calibrate(data, 0, h)
        if not np.isfinite(data[::4, ::4]).any():
            return None, 0.0, 0.0, "the frame has no valid pixels"
        location, scale = _background_stats(data)
        stars = detect_stars(data, max_stars=max_stars) if detect else np.empty((0, 3))
        return stars, location, scale, ""

    with ThreadPoolExecutor(min(workers, _ANALYSIS_WORKERS)) as pool:
        futures = [pool.submit(analyze, i) for i in range(len(readers))]
        analysis = []
        try:
            for i, future in enumerate(futures):
                analysis.append(future.result())
                if progress:
                    progress("analyze", i + 1, len(readers))
        except BaseException:
            # a raising progress callback means "cancel": drop the queued frames instead of analysing them
            for future in futures:
                future.cancel()
            raise
    return analysis


def _register(analysis, paths, reference: int | None, model: str):
    """Choose the reference and estimate every frame's transform to it."""
    candidates = [i for i, a in enumerate(analysis) if a[0] is not None and len(a[0]) >= MIN_STARS]
    if reference is None:
        if not candidates:
            raise RegistrationError(f"no frame has at least {MIN_STARS} usable stars")
        reference = candidates[len(candidates) // 2]
    elif not 0 <= reference < len(paths) or reference not in candidates:
        raise RegistrationError(f"reference frame {reference} is unreadable or has fewer than {MIN_STARS} stars")
    ref_stars = analysis[reference][0]

    registrations: dict[int, Registration] = {}
    failed: list[tuple[Path, str]] = []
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
    return reference, registrations, failed


def _effective_method(method: str, auto_winsorize: bool, n: int) -> str:
    return "winsorized" if method == "sigma" and auto_winsorize and n < SIGMA_MIN_FRAMES else method


def _combine_strips(shape, n, fetch, *, effective, sigma_low, sigma_high, iterations, max_strip_bytes, workers,
                    progress: Progress | None):
    """Pass 2: build the stack in horizontal strips. `fetch(k, y0, y1, dest)` fills dest (rows, W) with
    frame k's rows y0..y1 in output geometry (NaN where it has no data)."""
    h, w = shape
    rows_per_strip = max(1, min(h, max_strip_bytes // (n * w * 4)))
    buffer = np.empty(n * rows_per_strip * w, np.float32)
    out = np.empty(shape, np.float32)
    coverage = np.empty(shape, np.uint16)
    with ThreadPoolExecutor(workers) as pool:
        for y0 in range(0, h, rows_per_strip):
            y1 = min(h, y0 + rows_per_strip)
            stack = buffer[: n * (y1 - y0) * w].reshape(n, y1 - y0, w)
            list(pool.map(lambda k: fetch(k, y0, y1, stack[k]), range(n)))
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
    return out, coverage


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
    progress: Progress | None = None,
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
    _check_options(method, model, interpolation)
    paths, readers, shape, workers = _open_frames(paths, "stack_lights", workers)
    calibrate = _calibrator(shape, dark, bias, flat)
    w = shape[1]

    analysis = _analyze_frames(readers, calibrate, workers=workers, max_stars=max_stars, detect=True, progress=progress)
    reference, registrations, failed = _register(analysis, paths, reference, model)
    ref_location, ref_scale = analysis[reference][1], analysis[reference][2]

    used = sorted(registrations)
    n = len(used)
    effective = _effective_method(method, auto_winsorize, n)
    offsets = [(analysis[i][1], analysis[i][2]) for i in used]
    gains = [ref_scale / s if normalize and s > 0 else 1.0 for _, s in offsets]

    def fetch(k: int, y0: int, y1: int, dest: np.ndarray) -> None:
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
            dest[...] = slab
        else:
            dest[...] = warp_rows(slab, start, shape, matrix, y0, y1, interpolation=interpolation)

    out, coverage = _combine_strips(shape, n, fetch, effective=effective, sigma_low=sigma_low, sigma_high=sigma_high,
                                    iterations=iterations, max_strip_bytes=max_strip_bytes, workers=workers,
                                    progress=progress)
    header = readers[reference].header.copy()
    _strip_scaling(header)
    header["NCOMBINE"] = (n, "number of frames combined")
    _record_exposure(header, readers, used)
    header["HISTORY"] = (
        f"astrokit stack method={effective} frames={n}/{len(paths)} registration={model} "
        f"interpolation={interpolation} normalize={normalize}"
    )
    return StackResult(out, coverage, header, effective, reference, [paths[i] for i in used],
                       [registrations[i] for i in used], failed)


def register_files(
    paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    reference: int | None = None,
    model: str = "similarity",
    interpolation: str = "lanczos",
    max_stars: int = 200,
    prefix: str = "r_",
    workers: int | None = None,
    progress: Progress | None = None,
) -> RegisterResult:
    """Warp every frame into the reference frame's geometry and write it as `<prefix><name>.fits`.

    Pixels a frame does not cover are NaN. Frames whose stars cannot be matched are skipped and listed
    in `RegisterResult.failed`. progress is called as progress("analyze" | "register", done, total).
    """
    _check_options("sigma", model, interpolation)
    paths, readers, shape, workers = _open_frames(paths, "register_files", workers)
    analysis = _analyze_frames(readers, _calibrator(shape, None, None, None), workers=workers, max_stars=max_stars,
                               detect=True, progress=progress)
    reference, registrations, failed = _register(analysis, paths, reference, model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    used = sorted(registrations)
    h, w = shape
    reference_name = paths[reference].name

    def write(i: int) -> Path:
        data = np.empty((h, w), np.float32)
        readers[i].rows_into(0, h, data)
        matrix = registrations[i].matrix
        aligned = data if i == reference else warp_image(data, matrix, interpolation=interpolation)
        header = readers[i].header.copy()
        _strip_scaling(header)
        # Interpolation smooths noise, so a warped frame looks ~7% quieter than the unwarped reference.
        # The statistics used for normalization are recorded here, measured before warping, and read by stack_aligned.
        header["ASKLOC"] = (float(analysis[i][1]), "background level measured before warping")
        header["ASKSCL"] = (float(analysis[i][2]), "background noise measured before warping")
        header["HISTORY"] = f"astrokit registered to {reference_name} model={model} interpolation={interpolation}"
        target = out_dir / f"{prefix}{paths[i].stem}.fits"
        write_fits(target, aligned, header)
        return target

    outputs = []
    with ThreadPoolExecutor(min(workers, _WRITE_WORKERS)) as pool:
        futures = [pool.submit(write, i) for i in used]
        try:
            for done, future in enumerate(futures, start=1):
                outputs.append(future.result())
                if progress:
                    progress("register", done, len(used))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return RegisterResult(outputs, reference, outputs[used.index(reference)], [registrations[i] for i in used], failed)


def stack_aligned(
    paths: Sequence[str | Path],
    *,
    reference: int | None = None,
    method: str = "sigma",
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    iterations: int = 10,
    normalize: bool = True,
    auto_winsorize: bool = True,
    max_strip_bytes: int = 256_000_000,
    workers: int | None = None,
    progress: Progress | None = None,
) -> StackResult:
    """Stack frames that are already aligned (NaN marks missing data), as `stack_lights` does after warping.

    reference: index of the frame whose background level and noise the others are normalized to
    (default: the middle one); `StackResult.header` is copied from it.
    Frames written by `register_files` carry the level and noise measured before they were warped
    (ASKLOC/ASKSCL); those are used so that this gives the same normalization as `stack_lights`. For other
    frames they are measured on the data, which is fine unless only some frames were resampled.
    progress is called as progress("analyze" | "stack", done, total).
    """
    _check_options(method, None, None)
    paths, readers, shape, workers = _open_frames(paths, "stack_aligned", workers)
    analysis = _analyze_frames(readers, _calibrator(shape, None, None, None), workers=workers, max_stars=0,
                               detect=False, progress=progress)
    for i, reader in enumerate(readers):
        if not analysis[i][3] and "ASKLOC" in reader.header and "ASKSCL" in reader.header:
            analysis[i] = (analysis[i][0], float(reader.header["ASKLOC"]), float(reader.header["ASKSCL"]), "")
    usable = [i for i, a in enumerate(analysis) if not a[3]]
    failed = [(paths[i], a[3]) for i, a in enumerate(analysis) if a[3]]
    if not usable:
        raise ValueError("no readable frame with valid pixels")
    if reference is None:
        reference = usable[len(usable) // 2]
    elif reference not in usable:
        raise ValueError(f"reference frame {reference} is unreadable or has no valid pixels")
    ref_location, ref_scale = analysis[reference][1], analysis[reference][2]

    n = len(usable)
    effective = _effective_method(method, auto_winsorize, n)
    offsets = [(analysis[i][1], analysis[i][2]) for i in usable]
    gains = [ref_scale / s if normalize and s > 0 else 1.0 for _, s in offsets]

    def fetch(k: int, y0: int, y1: int, dest: np.ndarray) -> None:
        readers[usable[k]].rows_into(y0, y1, dest)
        if normalize:
            dest -= offsets[k][0]
            dest *= gains[k]
            dest += ref_location

    out, coverage = _combine_strips(shape, n, fetch, effective=effective, sigma_low=sigma_low, sigma_high=sigma_high,
                                    iterations=iterations, max_strip_bytes=max_strip_bytes, workers=workers,
                                    progress=progress)
    header = readers[reference].header.copy()
    _strip_scaling(header)
    for key in ("ASKLOC", "ASKSCL"):  # they describe the reference frame, not the stack
        header.remove(key, ignore_missing=True)
    header["NCOMBINE"] = (n, "number of frames combined")
    _record_exposure(header, readers, usable)
    header["HISTORY"] = f"astrokit stack of aligned frames method={effective} frames={n}/{len(paths)} normalize={normalize}"
    return StackResult(out, coverage, header, effective, reference, [paths[i] for i in usable], [], failed)
