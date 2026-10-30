import numpy as np
import pytest
from astropy.io import fits

from astrokit.io import read_fits, write_fits

RNG = np.random.default_rng(1)


def test_uint16_roundtrip_stays_integer(tmp_path):
    data = RNG.integers(0, 65535, size=(10, 12), dtype=np.uint16, endpoint=True)
    write_fits(tmp_path / "a.fits", data)
    img = read_fits(tmp_path / "a.fits")
    assert img.data.dtype == np.uint16 and img.data.dtype.isnative
    np.testing.assert_array_equal(img.data, data)


def test_float32_roundtrip(tmp_path):
    data = RNG.random((10, 12), dtype=np.float32)
    write_fits(tmp_path / "b.fits", data)
    img = read_fits(tmp_path / "b.fits")
    assert img.data.dtype == np.float32 and img.data.dtype.isnative
    np.testing.assert_array_equal(img.data, data)


def test_color_cube_keeps_channels_first(tmp_path):
    data = RNG.random((3, 8, 9), dtype=np.float32)
    write_fits(tmp_path / "c.fits", data)
    assert read_fits(tmp_path / "c.fits").data.shape == (3, 8, 9)


def test_header_and_bayer_pattern(tmp_path):
    write_fits(tmp_path / "d.fits", np.zeros((4, 4), np.uint16), {"EXPTIME": 30.0, "BAYERPAT": "rggb "})
    img = read_fits(tmp_path / "d.fits")
    assert img.header["EXPTIME"] == 30.0
    assert img.bayer_pattern == "RGGB"


def test_image_in_extension(tmp_path):
    data = RNG.random((5, 6), dtype=np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data)]).writeto(tmp_path / "e.fits")
    np.testing.assert_array_equal(read_fits(tmp_path / "e.fits").data, data)


def test_compressed_image(tmp_path):
    data = RNG.integers(0, 4000, size=(16, 16), dtype=np.int16)
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data)]).writeto(tmp_path / "f.fits")
    np.testing.assert_array_equal(read_fits(tmp_path / "f.fits").data, data)


def test_no_image_raises(tmp_path):
    fits.PrimaryHDU().writeto(tmp_path / "g.fits")
    with pytest.raises(ValueError):
        read_fits(tmp_path / "g.fits")
