import numpy as np
import pytest
from scipy.spatial import cKDTree

from astrokit.registration import (
    MODELS,
    RegistrationError,
    _apply,
    detect_stars,
    estimate_registration,
    source_rows,
    warp_image,
    warp_rows,
)

SHAPE = (800, 1200)
GRID = np.array([[x, y] for x in (0, 600, 1199) for y in (0, 400, 799)], float)


def make_field(n=150, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(40, SHAPE[1] - 40, n), rng.uniform(40, SHAPE[0] - 40, n)])
    flux = np.exp(rng.uniform(np.log(1500), np.log(30000), n))
    return xy, flux


def render(xy, flux, *, shape=SHAPE, fwhm=3.2, background=200.0, noise=4.0, seed=1, hot=()):
    rng = np.random.default_rng(seed)
    h, w = shape
    img = np.full(shape, background, np.float64)
    sigma = fwhm / 2.3548
    r = int(np.ceil(4 * sigma))
    for (x, y), f in zip(xy, flux):
        x0, y0 = int(round(x)), int(round(y))
        if x0 - r < 0 or y0 - r < 0 or x0 + r >= w or y0 + r >= h:
            continue
        xs, ys = np.arange(x0 - r, x0 + r + 1), np.arange(y0 - r, y0 + r + 1)
        img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] += f / (2 * np.pi * sigma**2) * np.outer(
            np.exp(-0.5 * ((ys - y) / sigma) ** 2), np.exp(-0.5 * ((xs - x) / sigma) ** 2))
    for y, x in hot:
        img[y, x] += 5000
    return (img + rng.normal(0, noise, shape)).astype(np.float32)


def similarity(angle_deg, scale, tx, ty):
    a = np.radians(angle_deg)
    c, s = scale * np.cos(a), scale * np.sin(a)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])


def corner_error(estimated, truth):
    return float(np.abs(_apply(estimated, GRID) - _apply(truth, GRID)).max())


def frame_pair(truth, **frame_kwargs):
    xy, flux = make_field()
    ref = render(xy, flux, seed=1)
    frame = render(_apply(np.linalg.inv(truth), xy), flux, seed=2, **frame_kwargs)
    return ref, frame


def test_detect_stars_finds_stars_with_subpixel_accuracy():
    xy, flux = make_field()
    stars = detect_stars(render(xy, flux))
    assert len(stars) > 100
    dist, _ = cKDTree(xy).query(stars[:, :2])
    assert np.median(dist) < 0.05 and np.percentile(dist, 90) < 0.15
    assert (np.diff(stars[:, 2]) <= 0).all()


def test_detect_stars_stops_at_a_high_threshold_when_the_field_is_rich():
    xy, flux = make_field(n=600, seed=4)
    img = render(xy, flux)
    stars = detect_stars(img, max_stars=100)
    assert len(stars) == 100 and (np.diff(stars[:, 2]) <= 0).all()
    assert stars[:, 2].min() > np.median(flux)
    fixed = detect_stars(img, max_stars=100, threshold=5.0)
    assert len(fixed) == 100 and fixed[:, 2].min() >= stars[:, 2].min() * 0.95


def test_binned_detection_keeps_full_resolution_accuracy():
    xy, flux = make_field()
    img = render(xy, flux)
    full = detect_stars(img, bin_factor=1)
    binned = detect_stars(img, bin_factor=2)
    assert len(binned) > 100 and (np.diff(binned[:, 2]) <= 0).all()
    dist, _ = cKDTree(xy).query(binned[:, :2])
    assert np.median(dist) < 0.05 and np.percentile(dist, 90) < 0.15
    same, _ = cKDTree(full[:, :2]).query(binned[:, :2])
    assert np.median(same) < 0.03 and (same < 0.5).mean() > 0.97


def test_binned_detection_handles_odd_sizes_hot_pixels_and_borders():
    xy, flux = make_field()
    hot = [(100, 100), (300, 700), (500, 201)]
    img = render(xy, flux, shape=(801, 1203), hot=hot)
    stars = detect_stars(img, bin_factor=2)
    assert len(stars) > 100
    assert all(np.hypot(stars[:, 0] - x, stars[:, 1] - y).min() > 2 for y, x in hot)
    dist, _ = cKDTree(xy).query(stars[:, :2])
    assert np.median(dist) < 0.05
    assert stars[:, 0].min() > 5 and stars[:, 1].min() > 5


def test_binned_detection_falls_back_to_full_resolution_when_few_stars():
    xy, flux = make_field(n=12, seed=3)
    img = render(xy, flux)
    assert np.array_equal(detect_stars(img, bin_factor=2), detect_stars(img, bin_factor=1))


def test_binning_switches_on_by_image_size(monkeypatch):
    import astrokit.registration as registration

    xy, flux = make_field()
    img = render(xy, flux)
    monkeypatch.setattr(registration, "_BIN_PIXELS", 100_000)
    assert np.array_equal(detect_stars(img), detect_stars(img, bin_factor=2))
    monkeypatch.setattr(registration, "_BIN_PIXELS", 10**9)
    assert np.array_equal(detect_stars(img), detect_stars(img, bin_factor=1))


def test_binning_default_starts_at_four_megapixels(monkeypatch):
    import astrokit.registration as registration

    calls = []
    monkeypatch.setattr(registration, "_detect_binned", lambda *a, **k: (calls.append("binned"), np.empty((0, 3)))[1])
    monkeypatch.setattr(registration, "_detect_full", lambda *a, **k: (calls.append("full"), np.empty((0, 3)))[1])
    detect_stars(np.zeros((2000, 2000), np.float32))  # exactly 4 MP: binned first, full only as the fallback
    assert calls == ["binned", "full"]
    calls.clear()
    detect_stars(np.zeros((1999, 2000), np.float32))
    assert calls == ["full"]


def test_registration_with_binned_detection_recovers_the_transform():
    truth = similarity(0.4, 1.0005, 30.4, -17.8)
    ref, frame = frame_pair(truth)
    registration = estimate_registration(detect_stars(ref, bin_factor=2), detect_stars(frame, bin_factor=2))
    assert corner_error(registration.matrix, truth) < 0.1 and registration.rms < 0.1


def test_detect_stars_ignores_hot_pixels_and_saturated_stars():
    xy, flux = make_field()
    hot = [(100, 100), (300, 700), (500, 200)]
    img = render(xy, flux, hot=hot)
    stars = detect_stars(img)
    assert all(np.hypot(stars[:, 0] - x, stars[:, 1] - y).min() > 2 for y, x in hot)
    unsat = detect_stars(img, saturation=1000.0)
    assert 0 < len(unsat) < len(stars)


def test_detect_stars_needs_2d_and_handles_empty_sky():
    with pytest.raises(ValueError):
        detect_stars(np.zeros((3, 50, 50), np.float32))
    noise = np.random.default_rng(5).normal(100, 5, SHAPE).astype(np.float32)
    assert detect_stars(noise).shape == (0, 3)


def test_recovers_known_similarity_transform():
    truth = similarity(0.4, 1.0005, 30.4, -17.8)
    ref, frame = frame_pair(truth)
    registration = estimate_registration(detect_stars(ref), detect_stars(frame))
    assert corner_error(registration.matrix, truth) < 0.1
    assert registration.rms < 0.1 and registration.n_stars > 80
    assert registration.rotation_deg == pytest.approx(0.4, abs=0.01)
    assert registration.scale == pytest.approx(1.0005, abs=1e-4)
    assert registration.translation == pytest.approx((30.4, -17.8), abs=0.2)


@pytest.mark.parametrize("model", MODELS)
def test_every_model_recovers_a_pure_shift(model):
    truth = similarity(0.0, 1.0, -41.7, 23.3)
    ref, frame = frame_pair(truth)
    registration = estimate_registration(detect_stars(ref), detect_stars(frame), model=model)
    assert corner_error(registration.matrix, truth) < 0.15


@pytest.mark.parametrize("model", ["affine", "homography"])
def test_affine_and_homography_recover_a_skewed_transform(model):
    truth = np.array([[1.002, 0.0009, 12.3], [-0.0006, 0.9992, -8.1], [0.0, 0.0, 1.0]])
    ref, frame = frame_pair(truth)
    registration = estimate_registration(detect_stars(ref), detect_stars(frame), model=model)
    assert corner_error(registration.matrix, truth) < 0.2


def test_robust_to_missing_extra_stars_and_shared_hot_pixels():
    truth = similarity(-0.3, 1.0, 55.0, 12.5)
    xy, flux = make_field()
    hot = [(100, 100), (300, 700), (500, 200), (650, 1100)]
    ref = render(xy, flux, seed=1, hot=hot)
    rng = np.random.default_rng(9)
    keep = rng.random(len(xy)) > 0.3
    extra_xy = np.column_stack([rng.uniform(40, 1160, 40), rng.uniform(40, 760, 40)])
    frame_xy = np.vstack([_apply(np.linalg.inv(truth), xy[keep]), extra_xy])
    frame_flux = np.concatenate([flux[keep], np.full(40, 8000.0)])
    frame = render(frame_xy, frame_flux, seed=2, hot=hot)
    registration = estimate_registration(detect_stars(ref), detect_stars(frame))
    assert corner_error(registration.matrix, truth) < 0.15


def test_unrelated_or_empty_fields_raise():
    xy, flux = make_field(seed=0)
    other_xy, other_flux = make_field(seed=77)
    ref = detect_stars(render(xy, flux))
    with pytest.raises(RegistrationError):
        estimate_registration(ref, detect_stars(render(other_xy, other_flux, seed=3)))
    with pytest.raises(RegistrationError):
        estimate_registration(ref, np.empty((0, 3)))


def test_invalid_arguments():
    stars = np.column_stack([np.arange(10.0), np.arange(10.0) ** 2, np.ones(10)])
    with pytest.raises(ValueError):
        estimate_registration(stars, stars, model="rubber-sheet")
    with pytest.raises(ValueError):
        warp_image(np.zeros((4, 4)), np.eye(3), interpolation="magic")


def test_warp_aligns_frame_with_reference():
    truth = similarity(0.4, 1.0, 30.4, -17.8)
    ref, frame = frame_pair(truth)
    ref_stars = detect_stars(ref)
    registration = estimate_registration(ref_stars, detect_stars(frame))
    warped = warp_image(frame, registration.matrix, fill=200.0)
    dist, _ = cKDTree(ref_stars[:, :2]).query(detect_stars(warped)[:, :2])
    inside = dist < 1.0
    assert inside.sum() > 60
    assert np.median(dist[inside]) < 0.1


def test_warp_uses_frame_to_reference_convention_and_nan_fill():
    img = np.random.default_rng(1).random((40, 60)).astype(np.float32)
    shift = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]])
    warped = warp_image(img, shift, interpolation="nearest")
    np.testing.assert_array_equal(warped[3:, 5:], img[:-3, :-5])
    assert np.isnan(warped[:3]).all() and np.isnan(warped[:, :5]).all()
    assert not np.isnan(warped[3:, 5:]).any()
    assert (warp_image(img, shift, interpolation="nearest", fill=-1.0)[:3] == -1.0).all()


@pytest.mark.parametrize("interpolation,margin", [("nearest", 0), ("linear", 1), ("cubic", 2), ("lanczos", 4)])
def test_identity_warp_keeps_interior_exact_and_marks_only_the_edge_invalid(interpolation, margin):
    img = np.random.default_rng(2).random((30, 40)).astype(np.float32)
    out = warp_image(img, np.eye(3), interpolation=interpolation)
    inner = (slice(margin, 30 - margin), slice(margin, 40 - margin))
    np.testing.assert_allclose(out[inner], img[inner], rtol=1e-6)
    assert np.isnan(out).sum() == out.size - img[inner].size


def test_planar_warp_matches_per_channel_and_output_shape():
    img = np.random.default_rng(3).random((3, 50, 70)).astype(np.float32)
    matrix = similarity(1.0, 1.0, 2.5, -1.5)
    both = warp_image(img, matrix, shape=(40, 60))
    assert both.shape == (3, 40, 60) and both.dtype == np.float32
    for c in range(3):
        np.testing.assert_array_equal(both[c], warp_image(img[c], matrix, shape=(40, 60)))


@pytest.mark.parametrize("interpolation", ["nearest", "linear", "cubic", "lanczos"])
@pytest.mark.parametrize("matrix", [
    similarity(0.4, 1.0003, 7.3, -11.6),
    similarity(-1.2, 1.0, -40.5, 25.2),
    np.array([[1.001, 0.0008, -3.2], [-0.0006, 0.9995, 9.9], [2e-6, -1e-6, 1.0]]),
])
def test_warp_rows_equals_the_same_rows_of_the_full_warp(matrix, interpolation):
    img = np.random.default_rng(6).random((200, 160)).astype(np.float32)
    full = warp_image(img, matrix, interpolation=interpolation)
    # OpenCV quantizes source coordinates to 1/1024 px for linear and cubic, so a shifted strip origin
    # can round differently: differences stay below 1e-4 of the data range (values here are in 0..1).
    atol = 1e-4 if interpolation in ("linear", "cubic") else 1e-6
    for y0, y1 in ((0, 37), (37, 120), (120, 200), (190, 200), (0, 200)):
        start, stop = source_rows(matrix, img.shape, y0, y1, interpolation)
        part = warp_rows(img[start:stop], start, img.shape, matrix, y0, y1, interpolation=interpolation)
        np.testing.assert_allclose(part, full[y0:y1], rtol=1e-6, atol=atol, equal_nan=True)


def test_warp_rows_handles_strips_outside_the_source():
    img = np.random.default_rng(7).random((100, 80)).astype(np.float32)
    far = similarity(0.0, 1.0, 0.0, 500.0)
    start, stop = source_rows(far, img.shape, 0, 20)
    assert stop == start
    assert np.isnan(warp_rows(img[start:stop], start, img.shape, far, 0, 20)).all()


def test_homography_warp_path():
    img = np.random.default_rng(4).random((60, 80)).astype(np.float32)
    matrix = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, 2.0], [1e-5, 0.0, 1.0]])
    assert warp_image(img, matrix, fill=0.0).shape == img.shape
