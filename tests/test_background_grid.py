"""Background extraction in two steps: the sample grid is computed first, can be edited, and is then used as it is."""

import numpy as np
import pytest

from astrokit.background import BackgroundGrid, BackgroundSettings, compute_grid, extract_background, extract_from_grid

H, W = 300, 420


def sky_with_target(seed=0, gradient=True, target=True):
    """A tilted sky with a broad bright 'galaxy' in the middle (the thing the surface must not follow)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tilt = (60.0 * (xx / W - 0.5) + 40.0 * (yy / H - 0.5)).astype(np.float32) if gradient else np.zeros((H, W), np.float32)
    blob = 900.0 * np.exp(-(((xx - 0.5 * W) / 55) ** 2 + ((yy - 0.5 * H) / 45) ** 2)).astype(np.float32) if target else 0.0
    image = (1000.0 + tilt + blob + rng.normal(0, 4, (H, W))).astype(np.float32)
    return image, tilt


def residual_tilt(corrected, tilt):
    """How much of the tilt is left in the sky corners (away from the target)."""
    corners = [(slice(0, 60), slice(0, 80)), (slice(0, 60), slice(-80, None)),
               (slice(-60, None), slice(0, 80)), (slice(-60, None), slice(-80, None))]
    means = np.array([corrected[c].mean() for c in corners])
    return float(means.max() - means.min())


# -- the grid object --------------------------------------------------------------------------------------------


def make_grid(n=4):
    return BackgroundGrid(np.linspace(10, 90, n), np.linspace(20, 80, n), np.ones(n, bool), 20, (100, 100))


def test_grid_editing_helpers():
    grid = make_grid()
    assert len(grid) == 4 and grid.active == 4
    index = grid.add(50.5, 60.25)
    assert index == 4 and len(grid) == 5 and grid.enabled[4] and (grid.x[4], grid.y[4]) == (50.5, 60.25)
    grid.add(-30, 500, enabled=False)  # kept inside the image
    assert (grid.x[5], grid.y[5]) == (0.0, 100.0) and not grid.enabled[5] and grid.active == 5
    grid.move(0, 33, 44)
    assert (grid.x[0], grid.y[0]) == (33.0, 44.0)
    grid.move(0, 1000, -5)
    assert (grid.x[0], grid.y[0]) == (100.0, 0.0)
    assert grid.toggle(1) is False and not grid.enabled[1] and grid.toggle(1) is True
    grid.remove(2)
    assert len(grid) == 5 and len(grid.y) == len(grid.enabled) == 5
    assert grid.nearest(50.5, 60.25)[0] == 3 and grid.nearest(50.5, 60.25)[1] == pytest.approx(0.0)
    copy = grid.copy()
    copy.remove(0)
    copy.enabled[:] = False
    assert len(grid) == 5 and grid.active > 0  # a copy is independent
    assert BackgroundGrid(np.empty(0), np.empty(0), np.empty(0, bool), 10, (5, 5)).nearest(1, 1) == (-1, float("inf"))


# -- step 1 -----------------------------------------------------------------------------------------------------


def test_the_grid_covers_the_image_and_switches_off_the_target():
    image, _ = sky_with_target()
    grid = compute_grid(image, BackgroundSettings(grid=12))
    assert grid.size == (W, H) and grid.box == round(max(H, W) / 12)
    assert len(grid) > 60 and 0 < grid.active < len(grid)
    assert grid.x.min() > 0 and grid.x.max() < W and grid.y.min() > 0 and grid.y.max() < H
    near_target = np.hypot(grid.x - W / 2, (grid.y - H / 2)) < 35
    assert near_target.any() and not grid.enabled[near_target].any()  # the galaxy is not background
    far = np.hypot(grid.x - W / 2, grid.y - H / 2) > 130
    assert grid.enabled[far].mean() > 0.9  # the empty sky is


def test_the_grid_of_a_colour_image_is_shared_by_all_channels():
    image, _ = sky_with_target()
    rgb = np.stack([image * 0.6, image, image * 0.8])
    grid = compute_grid(rgb, BackgroundSettings(grid=10))
    mono = compute_grid(image, BackgroundSettings(grid=10))
    assert len(grid) == len(mono) and grid.active > 0 and np.array_equal(grid.x, mono.x)


def test_the_ai_model_has_no_grid():
    image, _ = sky_with_target()
    with pytest.raises(ValueError, match="AI"):
        compute_grid(image, BackgroundSettings(model="ai"))
    with pytest.raises(ValueError, match="AI"):
        extract_from_grid(image, make_grid(), BackgroundSettings(model="ai"))


def test_progress_is_reported_by_stage():
    seen = []
    compute_grid(sky_with_target()[0], BackgroundSettings(), progress=lambda stage, done, total: seen.append(stage))
    assert {"sample", "fit"} <= set(seen)


# -- step 2 -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["polynomial", "rbf"])
def test_two_steps_remove_the_gradient_as_well_as_one(model):
    image, tilt = sky_with_target()
    settings = BackgroundSettings(model=model, order=2, grid=12)
    grid = compute_grid(image, settings)
    two = extract_from_grid(image, grid, settings)
    one = extract_background(image, settings)
    assert residual_tilt(two.corrected, tilt) < 0.1 * residual_tilt(image, tilt) + 2.0
    assert abs(residual_tilt(two.corrected, tilt) - residual_tilt(one.corrected, tilt)) < 3.0
    assert two.used == grid.active and two.total == len(grid) and len(two.samples) == 1
    assert two.background.shape == image.shape and np.isfinite(two.corrected).all()
    assert float(np.median(two.corrected)) == pytest.approx(two.sky_level[0], abs=60)  # the sky level is kept


def test_what_the_user_switches_on_is_used_exactly_with_no_automatic_rejection():
    image, tilt = sky_with_target()
    settings = BackgroundSettings(model="polynomial", order=2, grid=12)
    grid = compute_grid(image, settings)
    clean = extract_from_grid(image, grid, settings)
    near_target = np.hypot(grid.x - W / 2, grid.y - H / 2) < 70
    forced = grid.copy()
    forced.enabled[near_target] = True  # the user insists on the galaxy's points
    biased = extract_from_grid(image, forced, settings)
    assert forced.active > grid.active
    # the surface now follows the galaxy: more of it is removed than in the clean fit
    centre = (slice(H // 2 - 10, H // 2 + 10), slice(W // 2 - 10, W // 2 + 10))
    assert biased.corrected[centre].mean() < clean.corrected[centre].mean() - 50


def test_added_moved_and_removed_points_change_the_fit():
    image, tilt = sky_with_target()
    settings = BackgroundSettings(model="rbf", grid=12)
    grid = compute_grid(image, settings)
    base = extract_from_grid(image, grid, settings).background
    edited = grid.copy()
    edited.move(int(np.flatnonzero(edited.enabled)[0]), W - 5, H - 5)
    edited.remove(int(np.flatnonzero(edited.enabled)[3]))
    changed = extract_from_grid(image, edited, settings).background
    assert np.abs(changed - base).max() > 0.5
    fewer = grid.copy()
    fewer.enabled[:] = False
    fewer.enabled[:20] = True
    assert extract_from_grid(image, fewer, settings).used <= 20


def test_colour_images_are_fitted_per_channel_on_the_shared_points():
    image, tilt = sky_with_target()
    rgb = np.stack([image * 0.5 + 100, image, image * 1.2 - 50])
    settings = BackgroundSettings(model="polynomial", order=2, grid=10)
    grid = compute_grid(rgb, settings)
    result = extract_from_grid(rgb, grid, settings)
    assert result.corrected.shape == rgb.shape and len(result.samples) == 3 and len(result.sky_level) == 3
    for c in range(3):
        assert residual_tilt(result.corrected[c], tilt * (0.5, 1.0, 1.2)[c]) < 0.15 * residual_tilt(rgb[c], tilt * (0.5, 1.0, 1.2)[c]) + 2.0


def test_divide_correction_works_on_a_grid_too():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vignette = (1.0 - 0.3 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4).astype(np.float32)
    image = (2000 * vignette + np.random.default_rng(1).normal(0, 3, (H, W))).astype(np.float32)
    settings = BackgroundSettings(model="polynomial", order=2, grid=10, correction="divide")
    result = extract_from_grid(image, compute_grid(image, settings), settings)
    assert result.corrected.std() < 0.1 * image.std() + 4.0


def test_clear_errors():
    image, _ = sky_with_target()
    settings = BackgroundSettings(model="polynomial", order=3)
    grid = compute_grid(image, settings)
    few = grid.copy()
    few.enabled[:] = False
    few.enabled[:5] = True
    with pytest.raises(ValueError, match="켜져 있는 격자 점이"):
        extract_from_grid(image, few, settings)
    with pytest.raises(ValueError, match="격자는"):
        extract_from_grid(image[:, :200], grid, settings)


def test_two_points_on_one_pixel_do_not_break_an_rbf_fit():
    image, _ = sky_with_target()
    settings = BackgroundSettings(model="rbf", grid=10)
    grid = compute_grid(image, settings)
    twin = grid.copy()
    index = int(np.flatnonzero(twin.enabled)[0])
    twin.add(twin.x[index], twin.y[index])  # on top of an existing point
    assert np.isfinite(extract_from_grid(image, twin, settings).corrected).all()


def test_points_near_missing_pixels_are_ignored():
    image, _ = sky_with_target()
    image[:, :150] = np.nan  # a stack that does not cover the left side
    settings = BackgroundSettings(model="polynomial", order=1, grid=12)
    grid = compute_grid(image, settings)
    assert grid.x[grid.enabled].min() > 130  # nothing was measured over the empty part
    result = extract_from_grid(image, grid, settings)
    assert np.isnan(result.corrected[:, :100]).all() and np.isfinite(result.corrected[:, 200:]).all()
