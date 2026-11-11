import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_registration import render, similarity

from astrokit.io import write_fits
from astrokit.registration import RegistrationError, _apply, detect_stars
from astrokit.stacking import _background_stats, stack_lights

SHAPE = (500, 800)


def to_uint16(img):
    return np.rint(img).clip(0, 65535).astype(np.uint16)  # astype alone truncates: a -0.5 ADU bias


def make_field(n=90, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(60, SHAPE[1] - 60, n), rng.uniform(60, SHAPE[0] - 60, n)])
    flux = np.exp(rng.uniform(np.log(4000), np.log(40000), n))
    return xy, flux


def make_frames(tmp_path, n=12, *, noise=20.0, offsets=None, gains=None, seed=10, name="f"):
    """Frames of one sky, each shifted/rotated by a known matrix T_i (frame -> sky coordinates)."""
    xy, flux = make_field()
    rng = np.random.default_rng(seed)
    paths, matrices = [], []
    for i in range(n):
        matrix = similarity(rng.uniform(-0.3, 0.3), 1.0, rng.uniform(-25, 25), rng.uniform(-25, 25))
        img = render(_apply(np.linalg.inv(matrix), xy), flux, shape=SHAPE, background=0.0, noise=noise, seed=100 + i)
        img = img * (1.0 if gains is None else gains[i]) + (200.0 if offsets is None else offsets[i])
        path = tmp_path / f"{name}{i:02d}.fits"
        write_fits(path, to_uint16(img))
        paths.append(path)
        matrices.append(matrix)
    return paths, matrices, xy, flux


def truth_image(matrices, xy, flux, ref, background=200.0):
    return render(_apply(np.linalg.inv(matrices[ref]), xy), flux, shape=SHAPE, background=background, noise=0.0)


def background_mask(truth, coverage, n, background=200.0):
    mask = (truth - background < 0.5) & (coverage == n)
    mask[:12], mask[-12:], mask[:, :12], mask[:, -12:] = False, False, False, False
    return mask


def test_stack_reproduces_the_reference_geometry_and_improves_noise(tmp_path):
    paths, matrices, xy, flux = make_frames(tmp_path, 12)
    result = stack_lights(paths, reference=5)
    truth = truth_image(matrices, xy, flux, 5)
    assert result.method == "sigma" and len(result.used) == 12 and not result.failed
    assert result.data.shape == SHAPE and result.data.dtype == np.float32
    mask = background_mask(truth, result.coverage, 12)
    assert mask.sum() > 100_000
    residual = result.data[mask] - truth[mask]
    assert residual.std() < 20 / np.sqrt(12) * 1.25
    assert abs(residual.mean()) < 0.5
    stars = detect_stars(np.nan_to_num(result.data, nan=200.0))
    dist, _ = cKDTree(_apply(np.linalg.inv(matrices[5]), xy)).query(stars[:, :2])
    assert len(stars) > 60 and np.median(dist) < 0.1


def test_background_stats_have_sub_adu_resolution_on_integer_data():
    levels, scales = [], []
    for seed in range(12):
        sky = np.rint(np.random.default_rng(seed).normal(200, 14, (2000, 2000)))
        sky[500:520, 500:520] += 30000
        level, scale = _background_stats(sky.astype(np.float32))
        levels.append(level)
        scales.append(scale)
    assert np.ptp(levels) < 0.3 and abs(np.mean(levels) - 200) < 0.1
    assert np.ptp(scales) / np.mean(scales) < 0.01 and abs(np.mean(scales) / 14 - 1) < 0.02


def test_coverage_counts_frames_and_marks_uncovered_pixels(tmp_path):
    paths, *_ = make_frames(tmp_path, 12)
    result = stack_lights(paths, reference=5)
    assert result.coverage.max() == 12 and result.coverage.dtype == np.uint16
    assert (result.coverage[200:300, 300:500] == 12).all()
    assert (result.coverage < 12).any()
    assert np.isnan(result.data[result.coverage == 0]).all()
    assert not np.isnan(result.data[result.coverage > 0]).any()


def test_normalization_matches_the_reference_level_and_noise(tmp_path):
    offsets = [200.0 + 25.0 * i for i in range(12)]
    gains = [1.0 + 0.01 * i for i in range(12)]
    paths, matrices, xy, flux = make_frames(tmp_path, 12, offsets=offsets, gains=gains)
    truth = truth_image(matrices, xy, flux, 5, background=offsets[5])
    on = stack_lights(paths, reference=5, normalize=True)
    off = stack_lights(paths, reference=5, normalize=False)
    mask = background_mask(truth, on.coverage, 12, background=offsets[5])
    assert abs((on.data[mask] - truth[mask]).mean()) < 1.0
    assert abs((off.data[mask] - truth[mask]).mean()) > 5.0
    assert (on.data[mask] - truth[mask]).std() < 20 * gains[5] / np.sqrt(12) * 1.25


def test_dark_and_flat_are_applied(tmp_path):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    flat = (1.0 - 0.3 * (((yy - 250) / 250) ** 2 + ((xx - 400) / 400) ** 2) / 2).astype(np.float32)
    flat /= flat.mean()
    dark = np.full(SHAPE, 150.0, np.float32)
    dark[100, 100:110] += 4000
    rng = np.random.default_rng(3)
    xy, flux = make_field()
    paths, matrices = [], []
    for i in range(10):
        matrix = similarity(rng.uniform(-0.2, 0.2), 1.0, rng.uniform(-20, 20), rng.uniform(-20, 20))
        sky = render(_apply(np.linalg.inv(matrix), xy), flux, shape=SHAPE, background=200.0, noise=10.0, seed=50 + i)
        raw = sky * flat + dark
        paths.append(tmp_path / f"c{i}.fits")
        write_fits(paths[-1], to_uint16(raw))
        matrices.append(matrix)
    result = stack_lights(paths, reference=4, dark=dark, flat=flat)
    truth = truth_image(matrices, xy, flux, 4)
    mask = background_mask(truth, result.coverage, 10)
    assert abs((result.data[mask] - truth[mask]).mean()) < 1.0
    assert (result.data[mask] - truth[mask]).std() < 10 / np.sqrt(10) * 2.0


def test_unmatched_and_corrupt_frames_are_skipped_and_reported(tmp_path):
    paths, *_ = make_frames(tmp_path, 8)
    write_fits(paths[2], np.random.default_rng(1).normal(200, 20, SHAPE).clip(0, 65535).astype(np.uint16))
    paths[6].write_bytes(paths[6].read_bytes()[: 2880 * 3 + 1000])
    with pytest.warns(UserWarning):
        result = stack_lights(paths, reference=4)
    failed = dict(result.failed)
    assert set(failed) == {paths[2], paths[6]}
    assert "stars" in failed[paths[2]] and "truncated" in failed[paths[6]]
    assert len(result.used) == 6 and paths[2] not in result.used


def test_reference_without_stars_raises(tmp_path):
    paths, *_ = make_frames(tmp_path, 6)
    write_fits(paths[3], np.random.default_rng(2).normal(200, 20, SHAPE).clip(0, 65535).astype(np.uint16))
    with pytest.raises(RegistrationError):
        stack_lights(paths, reference=3)
    with pytest.raises(RegistrationError):
        stack_lights(paths, reference=99)


def test_default_reference_is_the_middle_usable_frame(tmp_path):
    paths, *_ = make_frames(tmp_path, 9)
    assert stack_lights(paths).reference == 4


def test_result_does_not_depend_on_strip_size_or_worker_count(tmp_path):
    paths, *_ = make_frames(tmp_path, 10)
    base = stack_lights(paths, reference=5)
    for kwargs in (dict(max_strip_bytes=1), dict(workers=1), dict(workers=3, max_strip_bytes=500_000)):
        other = stack_lights(paths, reference=5, **kwargs)
        # OpenCV rounds warp coordinates to 1/32 px, so a different strip origin can land a few pixels
        # (0.04% here, and an edge pixel's validity now and then) in the neighbouring bin; everything
        # else agrees to float precision.
        coverage_diff = np.abs(other.coverage.astype(int) - base.coverage)
        assert coverage_diff.max() <= 1 and (coverage_diff > 0).mean() < 1e-4
        diff = np.abs(other.data - base.data)
        assert np.nanmean(diff > 1e-3) < 0.002 and np.nanmax(diff) < 2.0


def test_method_selection_and_header(tmp_path):
    paths, *_ = make_frames(tmp_path, 10)
    assert stack_lights(paths, reference=5).method == "sigma"
    assert stack_lights(paths[:8], reference=3).method == "winsorized"
    assert stack_lights(paths[:8], reference=3, auto_winsorize=False).method == "sigma"
    for method in ("mean", "median", "winsorized"):
        result = stack_lights(paths, reference=5, method=method)
        assert result.method == method
        assert np.isfinite(result.data[200:300, 300:500]).all()
    header = stack_lights(paths, reference=5).header
    assert header["NCOMBINE"] == 10 and "BZERO" not in header and "astrokit stack" in str(header["HISTORY"])


def _with_exposure(paths, exposures):
    from astropy.io import fits

    for path, exposure in zip(paths, exposures):
        with fits.open(path, mode="update") as hdul:
            if exposure is not None:
                hdul[0].header["EXPTIME"] = exposure


def test_header_records_total_exposure_and_frame_count(tmp_path):
    from astrokit.stacking import stack_aligned

    paths, *_ = make_frames(tmp_path, 10)
    _with_exposure(paths, [20.0] * 10)
    for header in (stack_lights(paths, reference=5).header, stack_aligned(paths, reference=5).header):
        assert header["STACKCNT"] == 10 and header["NCOMBINE"] == 10
        assert header["EXPTIME"] == pytest.approx(200.0) and header["LIVETIME"] == pytest.approx(200.0)


def test_header_without_exposure_does_not_invent_one(tmp_path):
    paths, *_ = make_frames(tmp_path, 10)
    _with_exposure(paths, [20.0] * 9 + [None])  # one frame has no exposure: a partial sum would be wrong
    header = stack_lights(paths, reference=5).header
    assert header["STACKCNT"] == 10
    assert "EXPTIME" not in header and "LIVETIME" not in header


def test_progress_and_argument_validation(tmp_path):
    paths, *_ = make_frames(tmp_path, 6)
    seen = []
    stack_lights(paths, reference=2, progress=lambda stage, done, total: seen.append(stage))
    assert {"analyze", "stack"} <= set(seen)
    with pytest.raises(ValueError):
        stack_lights(paths, method="magic")
    with pytest.raises(ValueError):
        stack_lights(paths, model="rubber")
    with pytest.raises(ValueError):
        stack_lights(paths, interpolation="magic")
    with pytest.raises(ValueError):
        stack_lights([])
    with pytest.raises(ValueError):
        stack_lights(paths, dark=np.zeros((5, 5), np.float32))
    cube = tmp_path / "cube.fits"
    write_fits(cube, np.zeros((3,) + SHAPE, np.uint16))
    with pytest.raises(ValueError, match="usable stars"):  # a colour cube is accepted, but this one is empty
        stack_lights([cube])
    with pytest.raises(ValueError, match="calibrate the mosaics"):
        stack_lights([cube], dark=np.zeros(SHAPE, np.float32))
    with pytest.raises(ValueError, match="Bayer pattern"):
        stack_lights([cube], bayer="RGGB")
