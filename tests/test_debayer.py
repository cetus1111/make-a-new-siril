import numpy as np
import pytest

from astrokit.debayer import PATTERNS, bayer_pattern, debayer, shift_pattern


def scene(h=64, w=96):
    """A smooth colour scene, different in each channel, with values well above zero."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 3000 + 20 * x + 5 * y
    g = 6000 + 8 * x + 15 * y + 400 * np.sin(x / 9)
    b = 2000 + 3 * x + 25 * y
    return np.stack([r, g, b]).astype(np.float32)


def mosaic_of(rgb, pattern):
    h, w = rgb.shape[1:]
    out = np.empty((h, w), np.float32)
    for py in (0, 1):
        for px in (0, 1):
            out[py::2, px::2] = rgb["RGB".index(pattern[2 * py + px])][py::2, px::2]
    return out


@pytest.mark.parametrize("pattern", PATTERNS)
def test_smooth_scene_is_reconstructed(pattern):
    rgb = scene()
    result = debayer(mosaic_of(rgb, pattern), pattern)
    assert result.shape == rgb.shape and result.dtype == np.float32
    inner = (slice(None), slice(4, -4), slice(4, -4))
    assert np.abs(result[inner] - rgb[inner]).max() < 40  # linear ramps are exact; the sine costs a little


def test_measured_samples_are_kept_exactly():
    rgb = scene()
    mosaic = mosaic_of(rgb, "RGGB")
    result = debayer(mosaic, "RGGB")
    assert np.array_equal(result[0][0::2, 0::2], mosaic[0::2, 0::2])  # red at the red sites
    assert np.array_equal(result[2][1::2, 1::2], mosaic[1::2, 1::2])  # blue at the blue sites
    assert np.array_equal(result[1][0::2, 1::2], mosaic[0::2, 1::2])  # green at the green sites


def test_wrong_pattern_swaps_red_and_blue():
    rgb = scene()
    right = debayer(mosaic_of(rgb, "RGGB"), "RGGB")
    swapped = debayer(mosaic_of(rgb, "RGGB"), "BGGR")
    assert np.abs(right[0] - rgb[0])[8:-8, 8:-8].mean() < np.abs(swapped[0] - rgb[0])[8:-8, 8:-8].mean() / 10


def test_a_strip_of_rows_debayers_like_the_whole_frame():
    """Stacking debayers only the rows it needs plus a 2-row margin; the cropped result must match."""
    rng = np.random.default_rng(1)
    mosaic = rng.normal(5000, 300, (64, 96)).astype(np.float32)
    full = debayer(mosaic, "GBRG")
    for start in (0, 1, 7, 20, 33):
        a, b = max(0, start - 2), min(64, start + 12 + 2)
        strip = debayer(mosaic[a:b], shift_pattern("GBRG", a % 2))
        got = strip[:, start - a:start - a + 12]
        assert np.allclose(got, full[:, start:start + 12], atol=1e-3), start


def test_shift_pattern():
    assert shift_pattern("RGGB", 0, 0) == "RGGB"
    assert shift_pattern("RGGB", 1, 0) == "GBRG"
    assert shift_pattern("RGGB", 0, 1) == "GRBG"
    assert shift_pattern("RGGB", 1, 1) == "BGGR"
    assert shift_pattern("RGGB", 2, 2) == "RGGB"


def test_bayer_pattern_settings_and_header_offsets():
    header = {"BAYERPAT": " rggb "}
    assert bayer_pattern(header) == "RGGB"
    assert bayer_pattern(header, "off") is None and bayer_pattern(header, None) is None
    assert bayer_pattern(header, "bggr") == "BGGR"  # a forced pattern wins over the header
    assert bayer_pattern({"BAYERPAT": "RGGB", "XBAYROFF": 1, "YBAYROFF": 1}) == "BGGR"
    assert bayer_pattern({}) is None and bayer_pattern({"BAYERPAT": "CYGM"}) is None
    with pytest.raises(ValueError):
        bayer_pattern(header, "xyz")


def test_debayer_rejects_bad_input():
    with pytest.raises(ValueError):
        debayer(np.zeros((8, 8), np.float32), "ABCD")
    with pytest.raises(ValueError):
        debayer(np.zeros((2, 8), np.float32), "RGGB")
