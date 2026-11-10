import numpy as np
import pytest

from astrokit.gui import display

RNG = np.random.default_rng(0)


def noise(shape=(300, 400), mean=1000.0, sigma=50.0):
    return RNG.normal(mean, sigma, shape).astype(np.float32)


def auto_render(image, linked=True):
    stats = display.image_stats(image)
    black, white, midtone = display.auto_stretch_params(stats, linked)
    return display.render(image, black, white, "mtf", midtone)


def test_stats_are_robust_to_stars_and_ignore_nan():
    img = noise()
    img[100:105, 100:105] = 60000
    img[0, 0] = np.nan
    channel = display.image_stats(img).channels[0]
    assert abs(channel.median - 1000) < 3 and abs(channel.sigma - 50) < 3
    assert channel.minimum == float(np.nanmin(img)) and channel.maximum == 60000
    assert np.isfinite(channel.sample).all()


def test_stats_for_integer_and_rgb_images():
    ints = RNG.integers(0, 4000, (200, 300), dtype=np.uint16)
    stats = display.image_stats(ints)
    assert len(stats.channels) == 1 and stats.channels[0].minimum == ints.min() and stats.channels[0].maximum == ints.max()
    rgb = np.stack([noise((100, 120), m) for m in (500, 1000, 2000)])
    stats = display.image_stats(rgb)
    assert [round(c.median, -1) for c in stats.channels] == [500, 1000, 2000]
    assert abs(stats.combined.median - 1000) < 150


def test_auto_stretch_puts_the_median_background_at_25_percent_even_with_bright_stars():
    img = noise()
    img[100:110, 100:110] = 50000
    assert abs(float(np.median(auto_render(img))) - 0.25 * 255) < 3


def test_unlinked_rgb_equalizes_channels_and_linked_keeps_their_balance():
    rgb = np.stack([noise((120, 160), m) for m in (500, 1000, 2000)])
    unlinked = auto_render(rgb, linked=False)
    assert all(abs(float(np.median(unlinked[:, :, c])) - 64) < 4 for c in range(3))
    linked = auto_render(rgb, linked=True)
    medians = [float(np.median(linked[:, :, c])) for c in range(3)]
    assert medians[0] < medians[1] < medians[2]


def test_linear_mode_is_a_clipped_ramp_and_nan_is_black():
    ramp = np.tile(np.linspace(0, 100, 256, dtype=np.float32), (4, 1))
    ramp[0, 0] = np.nan
    out = display.render(ramp, 20.0, 80.0, "linear", 0.0)
    assert out[0, 0] == 0
    assert (out[1, ramp[1] <= 20] == 0).all() and (out[1, ramp[1] >= 80] == 255).all()
    middle = out[1, (ramp[1] > 20) & (ramp[1] < 80)].astype(int)
    assert (np.diff(middle) >= 0).all() and abs(int(out[1, np.argmin(np.abs(ramp[1] - 50))]) - 127) <= 2


def test_asinh_is_monotonic_brightens_faint_values_and_hits_the_ends():
    ramp = np.tile(np.linspace(0, 1, 512, dtype=np.float32), (2, 1))
    linear = display.render(ramp, 0.0, 1.0, "linear", 0.0)[0].astype(int)
    stretched = display.render(ramp, 0.0, 1.0, "asinh", 50.0)[0].astype(int)
    assert (np.diff(stretched) >= 0).all() and stretched[0] == 0 and stretched[-1] == 255
    assert stretched[40] > linear[40] + 30


def test_midtone_one_half_is_the_identity():
    ramp = np.tile(np.linspace(0, 1, 256, dtype=np.float32), (2, 1))
    np.testing.assert_array_equal(display.render(ramp, 0.0, 1.0, "mtf", 0.5), display.render(ramp, 0.0, 1.0, "linear", 0.0))


def test_integer_input_matches_the_same_values_as_float():
    ints = RNG.integers(0, 5000, (60, 80), dtype=np.uint16)
    np.testing.assert_array_equal(display.render(ints, 100.0, 4000.0, "asinh", 20.0),
                                  display.render(ints.astype(np.float32), 100.0, 4000.0, "asinh", 20.0))


def test_flip_reverses_the_rows():
    img = noise((50, 60))
    a = display.render(img, 900.0, 1100.0, "linear", 0.0)
    np.testing.assert_array_equal(display.render(img, 900.0, 1100.0, "linear", 0.0, flip=True), a[::-1])


def test_constant_and_all_nan_images_do_not_break():
    flat = np.full((40, 50), 7.0, np.float32)
    assert auto_render(flat).shape == (40, 50)
    nothing = np.full((40, 50), np.nan, np.float32)
    assert not auto_render(nothing).any()
    assert display.histogram(display.image_stats(nothing))[1][0].sum() == 0


def test_pyramid_halves_until_the_minimum_size_and_keeps_the_mean():
    base = RNG.integers(0, 256, (1000, 1500), dtype=np.uint8)
    levels = display.build_pyramid(base)
    assert [lv.shape for lv in levels] == [(1000, 1500), (500, 750), (250, 375), (125, 187)]
    assert all(abs(float(lv.mean()) - float(base.mean())) < 0.6 for lv in levels)
    rgb = display.build_pyramid(np.zeros((300, 200, 3), np.uint8))
    assert rgb[1].shape == (150, 100, 3)


def test_histogram_spans_the_central_values_per_channel():
    rgb = np.stack([noise((100, 120), m) for m in (500, 1000, 2000)])
    edges, counts = display.histogram(display.image_stats(rgb), bins=128)
    assert edges.shape == (129,) and len(counts) == 3 and all(c.shape == (128,) for c in counts)
    assert edges[0] < 600 and edges[-1] > 1900


def test_default_range_uses_the_black_point_and_a_high_percentile():
    img = noise()
    img[10:12, 10:12] = 60000
    stats = display.image_stats(img)
    black, white = display.default_range(stats, True, 99.9)
    auto_black = display.auto_stretch_params(stats, True)[0]
    assert black[0] == auto_black[0] and white[0] > 1100 and white[0] < 60000


@pytest.mark.parametrize("shape", [(4, 10, 10), (2, 10, 10), (3,), (2, 3, 4, 5)])
def test_unsupported_shapes_are_rejected(shape):
    with pytest.raises(ValueError):
        display.planes_of(np.zeros(shape))
