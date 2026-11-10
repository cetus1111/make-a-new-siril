import numpy as np
import pytest
from astropy.io import fits

from astrokit.calibration import (
    _clip_mean,
    _outlier_frames,
    _sigma_clip_fast,
    calibrate_files,
    calibrate_frame,
    combine_frames,
    make_master_bias,
    make_master_flat,
)
from astrokit.io import read_fits, write_fits

RNG = np.random.default_rng(2)
SHAPE = (24, 32)


def write_frames(tmp_path, arrays, name="f", dtype=None):
    paths = []
    for i, a in enumerate(arrays):
        p = tmp_path / f"{name}{i}.fits"
        write_fits(p, a if dtype is None else a.astype(dtype))
        paths.append(p)
    return paths


def noisy(base, n, sigma=5.0):
    return [(base + RNG.normal(0, sigma, base.shape)).astype(np.float32) for _ in range(n)]


def test_winsorized_rejects_single_huge_outlier_among_few_frames(tmp_path):
    frames = noisy(np.full(SHAPE, 500.0, np.float32), 7)
    frames[3][5, 6] += 20000
    paths = write_frames(tmp_path, frames)
    win = combine_frames(paths, method="winsorized", reject_outlier_frames=False)
    assert abs(win.data[5, 6] - 500) < 20
    assert combine_frames(paths, method="mean", reject_outlier_frames=False).data[5, 6] > 2000
    assert abs(combine_frames(paths, method="median", reject_outlier_frames=False).data[5, 6] - 500) < 20


def test_sigma_switches_to_winsorized_below_ten_frames(tmp_path):
    for n, expected in ((7, "winsorized"), (9, "winsorized"), (10, "sigma")):
        frames = noisy(np.full(SHAPE, 500.0, np.float32), n)
        frames[3][5, 6] += 20000
        auto = combine_frames(write_frames(tmp_path, frames, f"a{n}_"), reject_outlier_frames=False)
        assert auto.method == expected
        assert abs(auto.data[5, 6] - 500) < 20

    frames = noisy(np.full(SHAPE, 500.0, np.float32), 7)
    frames[3][5, 6] += 20000
    paths = write_frames(tmp_path, frames, "b_")
    plain = combine_frames(paths, method="sigma", auto_winsorize=False, reject_outlier_frames=False)
    assert plain.method == "sigma" and plain.data[5, 6] > 1000
    assert combine_frames(paths, method="winsorized", reject_outlier_frames=False).method == "winsorized"
    assert combine_frames(paths, method="mean", reject_outlier_frames=False).method == "mean"


def test_frame_count_for_switch_is_after_outlier_frame_rejection(tmp_path):
    frames = noisy(np.full(SHAPE, 500.0, np.float32), 10)
    frames[9] = frames[9] + 30000
    result = combine_frames(write_frames(tmp_path, frames), method="sigma")
    assert len(result.rejected) == 1 and len(result.used) == 9 and result.method == "winsorized"


def test_sigma_rejects_huge_outlier_when_there_are_enough_frames(tmp_path):
    frames = noisy(np.full(SHAPE, 500.0, np.float32), 20)
    frames[3][5, 6] += 20000
    master = combine_frames(write_frames(tmp_path, frames), method="sigma", reject_outlier_frames=False)
    assert abs(master.data[5, 6] - 500) < 10


@pytest.mark.parametrize("n", [2, 3, 4, 5, 9, 10, 20, 33, 50])
@pytest.mark.parametrize("low,high", [(3.0, 3.0), (2.0, 4.0), (1.0, 1.5)])
def test_fast_sigma_clip_matches_reference_kernel(n, low, high):
    stack = RNG.normal(500, 12, (n, 40, 100)).astype(np.float32)
    stack[RNG.integers(0, n, 200), RNG.integers(0, 40, 200), RNG.integers(0, 100, 200)] += 3000
    stack[:, 0, :] = 100.0
    stack[:, 1, :] = np.round(stack[:, 1, :])
    stack[0, 2, :5] = 0.0
    stack[:, 3, :] = np.round(stack[:, 3, :] / 40) * 40
    for iterations in (1, 10):
        np.testing.assert_allclose(
            _sigma_clip_fast(stack, low, high, iterations), _clip_mean(stack, low, high, iterations, False),
            rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("winsorized", [False, True])
def test_clipping_kernels_ignore_nan_like_a_shorter_stack(winsorized):
    n = 12
    stack = RNG.normal(500, 12, (n, 8, 10)).astype(np.float32)
    stack[RNG.integers(0, n, 20), RNG.integers(0, 8, 20), RNG.integers(0, 10, 20)] += 3000
    stack[RNG.random(stack.shape) < 0.3] = np.nan
    stack[:, 0, 0] = np.nan
    stack[1:, 0, 1] = np.nan
    fast = _sigma_clip_fast if not winsorized else None
    got = fast(stack, 3.0, 3.0, 10) if fast else _clip_mean(stack, 3.0, 3.0, 10, True)
    reference = _clip_mean(stack, 3.0, 3.0, 10, winsorized)
    np.testing.assert_allclose(got, reference, rtol=1e-6, atol=1e-4, equal_nan=True)
    assert np.isnan(got[0, 0]) and got[0, 1] == stack[0, 0, 1]
    for y in range(8):
        for x in range(10):
            valid = stack[:, y, x][~np.isnan(stack[:, y, x])]
            if len(valid) == 0:
                continue
            expected = _clip_mean(valid.reshape(-1, 1, 1), 3.0, 3.0, 10, winsorized)[0, 0]
            assert got[y, x] == pytest.approx(expected, rel=1e-6, abs=1e-4)


def test_clipping_leaves_clean_gaussian_data_almost_untouched(tmp_path):
    frames = noisy(np.full(SHAPE, 500.0, np.float32), 9, sigma=10.0)
    paths = write_frames(tmp_path, frames)
    plain = np.mean(frames, axis=0)
    for method in ("sigma", "winsorized"):
        got = combine_frames(paths, method=method, auto_winsorize=False, reject_outlier_frames=False).data
        assert np.abs(got - plain).mean() < 1.0
        assert abs(got.mean() - plain.mean()) < 0.3


def test_median_and_mean_match_numpy(tmp_path):
    frames = noisy(np.full(SHAPE, 300.0, np.float32), 5)
    paths = write_frames(tmp_path, frames)
    np.testing.assert_allclose(combine_frames(paths, method="median").data, np.median(frames, axis=0), rtol=1e-6)
    np.testing.assert_allclose(combine_frames(paths, method="mean").data, np.mean(frames, axis=0), rtol=1e-5)


def test_strip_size_does_not_change_result(tmp_path):
    paths = write_frames(tmp_path, noisy(np.full(SHAPE, 300.0, np.float32), 6))
    big = combine_frames(paths, method="sigma", auto_winsorize=False).data
    tiny = combine_frames(paths, method="sigma", auto_winsorize=False, max_strip_bytes=1).data
    np.testing.assert_array_equal(big, tiny)


def test_worker_count_does_not_change_result(tmp_path):
    arrays = [RNG.integers(0, 65535, SHAPE, dtype=np.uint16, endpoint=True) for _ in range(7)]
    paths = write_frames(tmp_path, arrays)
    kw = dict(method="sigma", auto_winsorize=False, reject_outlier_frames=False)
    one = combine_frames(paths, workers=1, **kw).data
    for workers in (2, 4, 16):
        many = combine_frames(paths, workers=workers, max_strip_bytes=1, **kw).data
        np.testing.assert_array_equal(one, many)


def test_uint16_with_bzero_is_read_correctly(tmp_path):
    arrays = [RNG.integers(0, 65535, SHAPE, dtype=np.uint16, endpoint=True) for _ in range(4)]
    paths = write_frames(tmp_path, arrays)
    got = combine_frames(paths, method="mean", reject_outlier_frames=False).data
    np.testing.assert_allclose(got, np.mean(arrays, axis=0, dtype=np.float64), rtol=1e-6)
    assert "BZERO" not in combine_frames(paths).header


def test_color_cube_is_supported(tmp_path):
    frames = noisy(np.full((3,) + SHAPE, 100.0, np.float32), 5)
    paths = write_frames(tmp_path, frames)
    got = combine_frames(paths, method="mean", max_strip_bytes=1).data
    assert got.shape == (3,) + SHAPE
    np.testing.assert_allclose(got, np.mean(frames, axis=0), rtol=1e-5)


def test_compressed_frames_are_supported(tmp_path):
    arrays = [RNG.integers(0, 4000, SHAPE, dtype=np.int16) for _ in range(3)]
    paths = []
    for i, a in enumerate(arrays):
        p = tmp_path / f"c{i}.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(a)]).writeto(p)
        paths.append(p)
    got = combine_frames(paths, method="mean", reject_outlier_frames=False).data
    np.testing.assert_allclose(got, np.mean(arrays, axis=0, dtype=np.float64), rtol=1e-5)


def test_truncated_file_raises(tmp_path):
    path = write_frames(tmp_path, [RNG.integers(0, 1000, (64, 64), dtype=np.uint16)])[0]
    path.write_bytes(path.read_bytes()[: 2880 + 1000])
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="truncated"):
        combine_frames([path, path], method="mean")


def test_float32_and_int32_frames(tmp_path):
    f32 = [RNG.random(SHAPE, dtype=np.float32) for _ in range(3)]
    i32 = [RNG.integers(-1000, 1000, SHAPE, dtype=np.int32) for _ in range(3)]
    np.testing.assert_allclose(
        combine_frames(write_frames(tmp_path, f32, "a"), method="mean").data, np.mean(f32, axis=0), rtol=1e-5)
    np.testing.assert_allclose(
        combine_frames(write_frames(tmp_path, i32, "b"), method="mean", reject_outlier_frames=False).data,
        np.mean(i32, axis=0, dtype=np.float64), rtol=1e-5, atol=1e-3)


def test_shape_mismatch_raises(tmp_path):
    paths = write_frames(tmp_path, [np.zeros(SHAPE, np.float32), np.zeros((10, 10), np.float32)])
    with pytest.raises(ValueError):
        combine_frames(paths)


def test_outlier_frame_detection():
    assert _outlier_frames(np.array([30000, 30100, 29900, 30050, 64000, 29950])).tolist() == [False] * 4 + [True, False]
    assert not _outlier_frames(np.array([490.0, 490.5, 490.2, 490.4])).any()
    assert not _outlier_frames(np.array([1.0, 100.0])).any()


def test_master_flat_rejects_overexposed_frame_and_is_normalized(tmp_path):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    vignette = 1.0 - 0.4 * (((yy - 12) / 12) ** 2 + ((xx - 16) / 16) ** 2) / 2
    bias = np.full(SHAPE, 500.0, np.float32)
    flats = [(20000 * vignette * s + bias + RNG.normal(0, 10, SHAPE)).astype(np.float32) for s in (1.0, 1.02, 0.98, 1.01, 0.99)]
    flats.append(np.full(SHAPE, 65000.0, np.float32))
    master = make_master_flat(write_frames(tmp_path, flats), bias=bias)
    assert len(master.rejected) == 1 and master.rejected[0].name == "f5.fits"
    assert master.data.mean() == pytest.approx(1.0, abs=1e-4)
    expected = vignette / vignette.mean()
    assert np.abs(master.data - expected).max() < 0.02


def test_calibration_flattens_a_synthetic_sky(tmp_path):
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    vignette = 1.0 - 0.4 * (((yy - 12) / 12) ** 2 + ((xx - 16) / 16) ** 2) / 2
    bias = np.full(SHAPE, 500.0, np.float32)
    hot = np.zeros(SHAPE, np.float32)
    hot[4, 7] = 3000
    dark_level = bias + hot + 20
    flats = [(20000 * vignette + bias + RNG.normal(0, 5, SHAPE)).astype(np.float32) for _ in range(6)]
    darks = [(dark_level + RNG.normal(0, 5, SHAPE)).astype(np.float32) for _ in range(6)]
    master_flat = make_master_flat(write_frames(tmp_path, flats, "fl"), bias=bias).data
    master_dark = combine_frames(write_frames(tmp_path, darks, "dk")).data
    light = (1000 * vignette + dark_level + RNG.normal(0, 5, SHAPE)).astype(np.float32)
    raw_spread = (light - dark_level).std()
    cal = calibrate_frame(light, dark=master_dark, flat=master_flat)
    assert cal.std() < raw_spread / 5
    assert cal.mean() == pytest.approx(1000 * vignette.mean(), rel=0.02)
    assert abs(cal[4, 7] - cal.mean()) < 50


def test_calibrate_frame_shape_mismatch():
    with pytest.raises(ValueError):
        calibrate_frame(np.zeros(SHAPE), dark=np.zeros((5, 5)))


def test_calibrate_files_roundtrip(tmp_path):
    light = RNG.integers(1000, 5000, SHAPE, dtype=np.uint16)
    dark = np.full(SHAPE, 100.0, np.float32)
    flat = np.full(SHAPE, 2.0, np.float32)
    src = write_frames(tmp_path, [light], "Light_")
    seen = []
    out = calibrate_files(src, tmp_path / "out", dark=dark, flat=flat, progress=lambda i, n: seen.append((i, n)))
    got = read_fits(out[0])
    assert got.data.dtype == np.float32 and "BZERO" not in got.header
    np.testing.assert_allclose(got.data, (light.astype(np.float32) - 100) / 2)
    assert out[0].name == "cal_Light_0.fits" and seen == [(1, 1)]


def test_make_master_bias_wrapper(tmp_path):
    paths = write_frames(tmp_path, noisy(np.full(SHAPE, 490.0, np.float32), 5, 1.0))
    master = make_master_bias(paths)
    assert master.header["NCOMBINE"] == 5 and abs(master.data.mean() - 490) < 1
