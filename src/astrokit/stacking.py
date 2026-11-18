"""Registration and stacking of mono and colour frames: calibrate, (debayer,) register, normalize, reject outliers, average.

Mono frames are 2D. One-shot-colour mosaics (`bayer="auto"` or a pattern name) are calibrated as
mosaics, debayered (`astrokit.debayer`), registered by their green plane and then handled as three
planes that share one transform; planar (C, H, W) files can be registered and stacked too.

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
from astrokit.debayer import bayer_pattern, debayer, shift_pattern
from astrokit.io import expand_frames, frame_name, write_fits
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


@dataclass
class _Frames:
    """The input frames of one run: readers, geometry and how a frame becomes planes.

    channels is 1 for mono frames and 3 for colour, either mosaics that are debayered on the fly
    (`pattern` is set) or planar (C, H, W) files.
    """

    paths: list[Path]
    readers: list[_FrameReader]
    shape: tuple[int, int]  # (height, width) of one plane
    channels: int
    pattern: str | None
    workers: int

    @property
    def detect_plane(self) -> int:
        """The plane the stars are searched in: green for colour (it has the most signal), else the only one."""
        return min(1, self.channels - 1)


def _open_frames(paths: Sequence[str | Path], who: str, workers: int | None, bayer: str | None = None) -> _Frames:
    """Open the frames. `bayer` is None (monochrome), "auto" (from each header's BAYERPAT) or a pattern name."""
    paths = expand_frames(paths)  # a SER file stands for all its frames
    if not paths:
        raise ValueError("no frames given")
    workers = max(1, min(len(paths), os.cpu_count() or 4) if workers is None else workers)
    readers = [_FrameReader(p) for p in paths]
    first = readers[0]
    if len(first.shape) == 3:
        channels, pattern = first.shape[0], None
        if bayer not in (None, "auto", "off"):
            raise ValueError(f"{who}: {first.path.name} is already a colour (3D) image, it has no Bayer pattern to apply")
    elif len(first.shape) == 2:
        pattern = bayer_pattern(first.header, bayer)
        channels = 3 if pattern else 1
    else:
        raise ValueError(f"{who} needs 2D or (C, H, W) frames, {first.path.name} has shape {first.shape}")
    for r in readers:
        if r.shape != first.shape:
            raise ValueError(f"{r.path.name} has shape {r.shape}, expected {first.shape}")
    return _Frames(paths, readers, tuple(first.shape[-2:]), channels, pattern, workers)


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


_DEBAYER_MARGIN = 2  # rows each side that the 5x5 demosaic filter needs
_DEBAYER_MIN_ROWS = 6


def _read_planes(frames: _Frames, i: int, calibrate, y0: int, y1: int) -> np.ndarray:
    """Rows y0..y1 of frame i as calibrated float32 planes (C, y1 - y0, W).

    A mosaic is calibrated first (dark and flat belong to the sensor's pixels) and then debayered from
    a slab that extends 2 rows past the strip, so the strip is identical to the same rows of the
    whole-frame result.
    """
    h, w = frames.shape
    reader = frames.readers[i]
    rows = y1 - y0
    if rows <= 0:
        return np.empty((frames.channels, 0, w), np.float32)
    if len(reader.shape) == 3:
        raw = np.empty((reader.shape[0] * rows, w), np.float32)
        reader.rows_into(y0, y1, raw)
        return raw.reshape(reader.shape[0], rows, w)
    if frames.pattern is None:
        slab = np.empty((rows, w), np.float32)
        reader.rows_into(y0, y1, slab)
        calibrate(slab, y0, y1)
        return slab[None]
    a = max(0, y0 - _DEBAYER_MARGIN)
    b = min(h, y1 + _DEBAYER_MARGIN)
    if b - a < _DEBAYER_MIN_ROWS:  # tiny strips: widen the slab (the extra rows are cropped away again)
        a, b = max(0, min(a, h - _DEBAYER_MIN_ROWS)), min(h, max(b, _DEBAYER_MIN_ROWS))
    slab = np.empty((b - a, w), np.float32)
    reader.rows_into(a, b, slab)
    calibrate(slab, a, b)
    planes = debayer(slab, shift_pattern(frames.pattern, a % 2))
    return planes[:, y0 - a:y0 - a + rows]


def _analyze_frames(frames: _Frames, calibrate, *, max_stars: int, detect: bool, progress: Progress | None):
    """Pass 1: per frame (stars | None, background level per plane, noise per plane, error message).

    The frame is calibrated (and debayered) before measuring; stars are searched in one plane.
    A colour frame keeps three planes in memory per worker, so pass `workers` low for huge frames.
    """
    h, w = frames.shape

    def analyze(i: int):
        try:
            planes = _read_planes(frames, i, calibrate, 0, h)
        except (ValueError, OSError) as error:
            return None, np.zeros(frames.channels), np.zeros(frames.channels), str(error)
        if not np.isfinite(planes[:, ::4, ::4]).any():
            return None, np.zeros(frames.channels), np.zeros(frames.channels), "the frame has no valid pixels"
        stats = np.array([_background_stats(plane) for plane in planes])
        stars = detect_stars(planes[frames.detect_plane], max_stars=max_stars) if detect else np.empty((0, 3))
        return stars, stats[:, 0], stats[:, 1], ""

    with ThreadPoolExecutor(min(frames.workers, _ANALYSIS_WORKERS)) as pool:
        futures = [pool.submit(analyze, i) for i in range(len(frames.readers))]
        analysis = []
        try:
            for i, future in enumerate(futures):
                analysis.append(future.result())
                if progress:
                    progress("analyze", i + 1, len(frames.readers))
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


def _normalizer(analysis, used: Sequence[int], reference: int, normalize: bool):
    """Per frame k (index into `used`): a function matching its planes' level and noise to the reference's."""
    ref_location, ref_scale = analysis[reference][1], analysis[reference][2]
    steps = []
    for i in used:
        location, scale = analysis[i][1], analysis[i][2]
        gain = np.divide(ref_scale, scale, out=np.ones_like(ref_scale), where=scale > 0) if normalize else None
        steps.append((location.astype(np.float32)[:, None, None],
                      None if gain is None else gain.astype(np.float32)[:, None, None]))
    ref = ref_location.astype(np.float32)[:, None, None]

    def apply(k: int, planes: np.ndarray) -> None:
        if not normalize or not planes.shape[1]:
            return
        location, gain = steps[k]
        planes -= location
        planes *= gain
        planes += ref

    return apply


def _combine_strips(shape, n, channels, fetch, *, effective, sigma_low, sigma_high, iterations, max_strip_bytes,
                    workers, progress: Progress | None):
    """Pass 2: build the stack in horizontal strips, one colour plane at a time.

    `fetch(k, y0, y1, dest)` fills dest (channels, rows, W) with frame k's rows y0..y1 in output
    geometry (NaN where it has no data). Returns the stack (channels, H, W) and, per pixel, the number
    of frames that had data (all planes share it).
    """
    h, w = shape
    rows_per_strip = max(1, min(h, max_strip_bytes // (n * channels * w * 4)))
    buffer = np.empty(channels * n * rows_per_strip * w, np.float32)
    out = np.empty((channels, h, w), np.float32)
    coverage = np.empty(shape, np.uint16)
    with ThreadPoolExecutor(workers) as pool:
        for y0 in range(0, h, rows_per_strip):
            y1 = min(h, y0 + rows_per_strip)
            strip = buffer[: channels * n * (y1 - y0) * w].reshape(channels, n, y1 - y0, w)
            list(pool.map(lambda k: fetch(k, y0, y1, strip[:, k]), range(n)))
            for c in range(channels):
                stack = strip[c]
                if effective == "sigma":
                    res = _sigma_clip_fast(stack, float(sigma_low), float(sigma_high), int(iterations))
                elif effective == "winsorized":
                    res = _clip_mean(stack, float(sigma_low), float(sigma_high), int(iterations), True)
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        res = np.nanmean(stack, axis=0) if effective == "mean" else np.nanmedian(stack, axis=0)
                out[c, y0:y1] = res
                if c == 0:
                    coverage[y0:y1] = np.count_nonzero(~np.isnan(stack), axis=0)
            if progress:
                progress("stack", y1, h)
    return out, coverage


def _output_header(reference_header: fits.Header, frames: _Frames) -> fits.Header:
    """The reference frame's header, made to describe the stack (no scaling keywords, no mosaic pattern)."""
    header = reference_header.copy()
    _strip_scaling(header)
    if frames.channels > 1:
        for key in ("BAYERPAT", "XBAYROFF", "YBAYROFF"):
            header.remove(key, ignore_missing=True)
    if frames.channels == 3:
        header["CTYPE3"] = ("RGB", "planes are red, green, blue")
    return header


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
    bayer: str | None = None,
    progress: Progress | None = None,
) -> StackResult:
    """Stack light frames (2D mosaics/mono, or colour (C, H, W) files) into the geometry of a reference frame.

    dark/bias/flat: master frames applied as `(frame - dark) / flat` (bias only if no dark).
    reference: index of the reference frame; default is the middle one among frames with enough stars.
    normalize: match every frame's background level and noise to the reference (additive plus scaling),
    separately for each colour plane, before rejection; without it a slowly changing sky level makes
    clipping reject values systematically.
    method / sigma_low / sigma_high / iterations / auto_winsorize: as in `combine_frames`.
    bayer: None stacks 2D frames as monochrome. "auto" or a pattern name (RGGB, GRBG, GBRG, BGGR)
    treats them as one-shot-colour mosaics: each is calibrated, debayered, registered by its green
    plane and stacked per colour, giving a (3, H, W) result.
    Frames whose stars cannot be matched are skipped and listed in `StackResult.failed`.
    Pixels no frame covers are NaN; `coverage` counts the frames averaged at each pixel.
    progress: called as progress("analyze" | "stack", done, total); an exception it raises (e.g. to
    cancel) aborts the stack and propagates, after at most a few frames still being analysed.
    workers: threads for reading and warping; star detection uses at most 4 at a time (it needs
    several hundred MB per frame at 26 MP, more for colour), so pass workers=1 on a low-memory machine.
    """
    _check_options(method, model, interpolation)
    frames = _open_frames(paths, "stack_lights", workers, bayer)
    shape, channels = frames.shape, frames.channels
    if len(frames.readers[0].shape) == 3 and any(m is not None for m in (dark, bias, flat)):
        raise ValueError("colour (3D) frames are not calibrated here: calibrate the mosaics before debayering")
    calibrate = _calibrator(shape, dark, bias, flat)

    analysis = _analyze_frames(frames, calibrate, max_stars=max_stars, detect=True, progress=progress)
    reference, registrations, failed = _register(analysis, frames.paths, reference, model)

    used = sorted(registrations)
    n = len(used)
    effective = _effective_method(method, auto_winsorize, n)
    match_level = _normalizer(analysis, used, reference, normalize)

    def fetch(k: int, y0: int, y1: int, dest: np.ndarray) -> None:
        i = used[k]
        matrix = None if i == reference else registrations[i].matrix
        start, stop = (y0, y1) if matrix is None else source_rows(matrix, shape, y0, y1, interpolation)
        planes = _read_planes(frames, i, calibrate, start, stop)
        match_level(k, planes)
        if matrix is None:
            dest[...] = planes
        else:
            for c in range(channels):
                dest[c] = warp_rows(planes[c], start, shape, matrix, y0, y1, interpolation=interpolation)

    out, coverage = _combine_strips(shape, n, channels, fetch, effective=effective, sigma_low=sigma_low,
                                    sigma_high=sigma_high, iterations=iterations, max_strip_bytes=max_strip_bytes,
                                    workers=frames.workers, progress=progress)
    header = _output_header(frames.readers[reference].header, frames)
    header["NCOMBINE"] = (n, "number of frames combined")
    _record_exposure(header, frames.readers, used)
    colour = f" debayer={frames.pattern}" if frames.pattern else ""
    header["HISTORY"] = (
        f"astrokit stack method={effective} frames={n}/{len(frames.paths)} registration={model} "
        f"interpolation={interpolation} normalize={normalize}{colour}"
    )
    return StackResult(out if channels > 1 else out[0], coverage, header, effective, reference,
                       [frames.paths[i] for i in used], [registrations[i] for i in used], failed)


def _stat_keys(channels: int) -> list[tuple[str, str]]:
    """Header keywords that carry each plane's pre-warp (level, noise) in a registered frame."""
    return [("ASKLOC", "ASKSCL")] if channels == 1 else [(f"ASKLOC{c + 1}", f"ASKSCL{c + 1}") for c in range(channels)]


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
    bayer: str | None = None,
    progress: Progress | None = None,
) -> RegisterResult:
    """Warp every frame into the reference frame's geometry and write it as `<prefix><name>.fits`.

    Pixels a frame does not cover are NaN. Frames whose stars cannot be matched are skipped and listed
    in `RegisterResult.failed`. progress is called as progress("analyze" | "register", done, total).
    With `bayer` ("auto" or a pattern name) mosaics are debayered first and written as (3, H, W) files.
    """
    _check_options("sigma", model, interpolation)
    frames = _open_frames(paths, "register_files", workers, bayer)
    paths, channels = frames.paths, frames.channels
    calibrate = _calibrator(frames.shape, None, None, None)
    analysis = _analyze_frames(frames, calibrate, max_stars=max_stars, detect=True, progress=progress)
    reference, registrations, failed = _register(analysis, paths, reference, model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    used = sorted(registrations)
    h, w = frames.shape
    reference_name = paths[reference].name
    keys = _stat_keys(channels)

    def write(i: int) -> Path:
        planes = _read_planes(frames, i, calibrate, 0, h)
        matrix = registrations[i].matrix
        if i == reference:
            aligned = planes
        else:
            aligned = np.stack([warp_image(plane, matrix, interpolation=interpolation) for plane in planes])
        header = _output_header(frames.readers[i].header, frames)
        # Interpolation smooths noise, so a warped frame looks ~7% quieter than the unwarped reference.
        # The statistics used for normalization are recorded here, measured before warping, and read by stack_aligned.
        for c, (loc_key, scale_key) in enumerate(keys):
            header[loc_key] = (float(analysis[i][1][c]), "background level measured before warping")
            header[scale_key] = (float(analysis[i][2][c]), "background noise measured before warping")
        colour = f" debayer={frames.pattern}" if frames.pattern else ""
        header["HISTORY"] = f"astrokit registered to {reference_name} model={model} interpolation={interpolation}{colour}"
        target = out_dir / f"{prefix}{frame_name(paths[i])}.fits"
        write_fits(target, aligned if channels > 1 else aligned[0], header)
        return target

    outputs = []
    with ThreadPoolExecutor(min(frames.workers, _WRITE_WORKERS)) as pool:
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

    Frames are mono (H, W) or colour (C, H, W), such as the output of `register_files`; a colour stack
    is combined plane by plane.
    reference: index of the frame whose background level and noise the others are normalized to
    (default: the middle one); `StackResult.header` is copied from it.
    Frames written by `register_files` carry the level and noise measured before they were warped
    (ASKLOC/ASKSCL); those are used so that this gives the same normalization as `stack_lights`. For other
    frames they are measured on the data, which is fine unless only some frames were resampled.
    progress is called as progress("analyze" | "stack", done, total).
    """
    _check_options(method, None, None)
    frames = _open_frames(paths, "stack_aligned", workers)
    paths, readers, shape, channels = frames.paths, frames.readers, frames.shape, frames.channels
    calibrate = _calibrator(shape, None, None, None)
    analysis = _analyze_frames(frames, calibrate, max_stars=0, detect=False, progress=progress)
    keys = _stat_keys(channels)
    for i, reader in enumerate(readers):
        if not analysis[i][3] and all(k in reader.header for pair in keys for k in pair):
            analysis[i] = (analysis[i][0], np.array([float(reader.header[a]) for a, _ in keys]),
                           np.array([float(reader.header[b]) for _, b in keys]), "")
    usable = [i for i, a in enumerate(analysis) if not a[3]]
    failed = [(paths[i], a[3]) for i, a in enumerate(analysis) if a[3]]
    if not usable:
        raise ValueError("no readable frame with valid pixels")
    if reference is None:
        reference = usable[len(usable) // 2]
    elif reference not in usable:
        raise ValueError(f"reference frame {reference} is unreadable or has no valid pixels")

    n = len(usable)
    effective = _effective_method(method, auto_winsorize, n)
    match_level = _normalizer(analysis, usable, reference, normalize)

    def fetch(k: int, y0: int, y1: int, dest: np.ndarray) -> None:
        planes = _read_planes(frames, usable[k], calibrate, y0, y1)
        match_level(k, planes)
        dest[...] = planes

    out, coverage = _combine_strips(shape, n, channels, fetch, effective=effective, sigma_low=sigma_low,
                                    sigma_high=sigma_high, iterations=iterations, max_strip_bytes=max_strip_bytes,
                                    workers=frames.workers, progress=progress)
    header = _output_header(readers[reference].header, frames)
    for pair in keys:  # they describe the reference frame, not the stack
        for key in pair:
            header.remove(key, ignore_missing=True)
    header["NCOMBINE"] = (n, "number of frames combined")
    _record_exposure(header, readers, usable)
    header["HISTORY"] = f"astrokit stack of aligned frames method={effective} frames={n}/{len(paths)} normalize={normalize}"
    return StackResult(out if channels > 1 else out[0], coverage, header, effective, reference,
                       [paths[i] for i in usable], [], failed)
