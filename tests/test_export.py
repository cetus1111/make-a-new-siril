"""Saving the picture on screen as FITS, PNG, TIFF or JPEG, in 8, 16 and 32 bits."""

import io

import cv2
import numpy as np
import pytest
import tifffile
from astropy.io import fits
from PIL import Image

from astrokit import export
from astrokit.export import ExportSettings, export_image, with_suffix
from astrokit.gui import display


def read_png(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)


def settings(**kwargs):
    kwargs.setdefault("flip", False)
    return ExportSettings(**kwargs)


def colour_image():
    """Red, green and blue planes with different values, 12 rows by 20 columns."""
    return np.stack([np.full((12, 20), 1000.0), np.full((12, 20), 30000.0), np.full((12, 20), 60000.0)]).astype(np.float32)


def ramp(h=12, w=20):
    """Values that increase down the rows, to see which way a file is turned."""
    return np.tile(np.arange(h, dtype=np.float32)[:, None] * 100, (1, w))


# -- FITS -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("depth, bitpix, dtype", [("uint8", 8, np.uint8), ("uint16", 16, np.uint16), ("float32", -32, np.float32)])
def test_fits_in_three_depths(tmp_path, depth, bitpix, dtype):
    data = np.clip(ramp(), 0, 250).astype(np.float32)
    report = export_image(tmp_path / "a", data, fits.Header({"EXPTIME": 20.0, "OBJECT": "M51"}),
                          settings(format="fits", depth=depth, source="linear"))
    assert report.path == tmp_path / "a.fits" and report.size == report.path.stat().st_size
    with fits.open(report.path, do_not_scale_image_data=False) as hdul:
        assert hdul[0].header["BITPIX"] == bitpix and hdul[0].data.dtype.newbyteorder("=") == dtype
        assert hdul[0].header["EXPTIME"] == 20.0 and hdul[0].header["OBJECT"] == "M51"  # the header comes along
        assert "astrokit export" in str(hdul[0].header["HISTORY"])
        assert np.array_equal(hdul[0].data, data.astype(dtype))
    assert report.clipped == 0 and report.notes == []


def test_a_16_bit_fits_is_a_standard_unsigned_file(tmp_path):
    data = np.array([[0.0, 1.0], [40000.0, 65535.0]], np.float32)
    path = export_image(tmp_path / "u16.fits", data, None, settings(format="fits", depth="uint16", source="linear")).path
    with fits.open(path, do_not_scale_image_data=True) as hdul:
        assert hdul[0].header["BITPIX"] == 16 and hdul[0].header["BZERO"] == 32768 and hdul[0].header["BSCALE"] == 1
    assert fits.getdata(path).tolist() == [[0, 1], [40000, 65535]]


def test_fits_keeps_the_array_order_and_colour_planes(tmp_path):
    data = np.stack([ramp(), ramp() + 1, ramp() + 2])
    path = export_image(tmp_path / "c", data, None, settings(format="fits", depth="float32", source="linear", flip=True)).path
    out = fits.getdata(path)
    assert out.shape == (3, 12, 20) and np.array_equal(out, data)  # no flip, no reordering: FITS is the data


def test_an_old_scaling_in_the_header_is_not_carried_over(tmp_path):
    header = fits.Header({"BZERO": 32768, "BSCALE": 1.0, "BLANK": -1})
    path = export_image(tmp_path / "h", ramp(), header, settings(format="fits", depth="float32", source="linear")).path
    h = fits.getheader(path)
    assert "BZERO" not in h and "BLANK" not in h


def test_a_stretched_fits_is_marked_as_not_linear(tmp_path):
    visible = np.linspace(0, 1, 240, dtype=np.float32).reshape(12, 20)
    path = export_image(tmp_path / "s", ramp(), None, settings(format="fits", depth="float32", source="stretched"), visible).path
    assert fits.getheader(path)["ASKSTR"] is True and np.allclose(fits.getdata(path), visible)


# -- PNG --------------------------------------------------------------------------------------------------------


def test_png_8_bit_stretched_matches_what_the_viewer_draws(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.normal(5000, 100, (40, 60)).astype(np.float32)
    image[10:14, 20:24] += 9000
    black, white, mode, param = np.array([4800.0]), np.array([9000.0]), "mtf", np.array([0.2])
    shown = display.render(image, black, white, mode, param)  # what the canvas shows
    unit = display.stretch_unit(image, black, white, mode, param)
    path = export_image(tmp_path / "p", image, None, settings(format="png", depth="uint8", source="stretched"), unit).path
    assert np.array_equal(np.array(Image.open(path)), shown)  # identical to the screen, pixel by pixel


def test_png_16_bit_gray_and_colour(tmp_path):
    gray = np.array([[0.0, 100.0], [30000.0, 65535.0]], np.float32)
    path = export_image(tmp_path / "g", gray, None, settings(format="png", depth="uint16", source="linear")).path
    decoded = read_png(path)
    assert decoded.dtype == np.uint16 and decoded.tolist() == [[0, 100], [30000, 65535]]
    rgb = colour_image()
    out = read_png(export_image(tmp_path / "c", rgb, None, settings(format="png", depth="uint16", source="linear")).path)
    assert out.shape == (12, 20, 3) and out[0, 0].tolist()[::-1] == [1000, 30000, 60000]  # OpenCV decodes BGR; the file is RGB


def test_colours_are_not_swapped(tmp_path):
    red = np.stack([np.full((6, 6), 255.0), np.zeros((6, 6)), np.zeros((6, 6))]).astype(np.float32)
    for fmt in ("png", "tiff"):
        path = export_image(tmp_path / f"red_{fmt}", red, None, settings(format=fmt, depth="uint8", source="linear")).path
        pixel = np.array(Image.open(path))[0, 0]
        assert pixel.tolist() == [255, 0, 0]  # an independent reader sees red, not blue


def test_pictures_are_written_in_screen_orientation_and_fits_is_not(tmp_path):
    data = ramp()  # row 0 holds 0, the last row 1100
    flipped = export_image(tmp_path / "f", data, None, settings(format="png", depth="uint16", source="linear", flip=True)).path
    straight = export_image(tmp_path / "s", data, None, settings(format="png", depth="uint16", source="linear", flip=False)).path
    assert read_png(flipped)[0, 0] == 1100 and read_png(flipped)[-1, 0] == 0  # first stored row is the bottom, as in the viewer
    assert read_png(straight)[0, 0] == 0
    fits_path = export_image(tmp_path / "x", data, None, settings(format="fits", depth="float32", source="linear", flip=True)).path
    assert fits.getdata(fits_path)[0, 0] == 0


# -- TIFF and JPEG -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("depth, dtype", [("uint8", np.uint8), ("uint16", np.uint16), ("float32", np.float32)])
def test_tiff_in_three_depths_read_by_another_library(tmp_path, depth, dtype):
    data = np.clip(ramp(), 0, 250).astype(np.float32)
    path = export_image(tmp_path / "t", data, None, settings(format="tiff", depth=depth, source="linear")).path
    assert path.suffix == ".tif"
    out = tifffile.imread(path)
    assert out.dtype == dtype and np.array_equal(out, data.astype(dtype))


def test_colour_float_tiff(tmp_path):
    rgb = colour_image() / 65535.0
    out = tifffile.imread(export_image(tmp_path / "c", rgb, None, settings(format="tiff", depth="float32", source="linear")).path)
    assert out.shape == (12, 20, 3) and np.allclose(out[0, 0], rgb[:, 0, 0], atol=1e-6)


def test_jpeg_quality_changes_the_size_and_only_8_bit_exists(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.integers(0, 255, (80, 120)).astype(np.float32)
    small = export_image(tmp_path / "q20", data, None, settings(format="jpeg", depth="uint8", source="linear", jpeg_quality=20)).size
    large = export_image(tmp_path / "q95", data, None, settings(format="jpeg", depth="uint8", source="linear", jpeg_quality=95)).size
    assert small < large
    assert Image.open(tmp_path / "q95.jpg").size == (120, 80)
    with pytest.raises(ValueError, match="cannot be written as"):
        export_image(tmp_path / "x", data, None, settings(format="jpeg", depth="uint16", source="linear"))
    with pytest.raises(ValueError, match="cannot be written as"):
        export_image(tmp_path / "y", data, None, settings(format="png", depth="float32", source="linear"))


# -- what happens to the values -----------------------------------------------------------------------------------


def test_values_outside_the_range_are_clipped_and_counted(tmp_path):
    data = np.array([[-50.0, 0.0, 100.0], [255.0, 300.0, 70000.0]], np.float32)
    report = export_image(tmp_path / "c", data, None, settings(format="png", depth="uint8", source="linear"))
    assert read_png(report.path).tolist() == [[0, 0, 100], [255, 255, 255]]
    assert report.clipped == 3 and report.clipped_fraction == pytest.approx(0.5) and any("잘라" in n for n in report.notes)
    assert export.estimate_clipping(data, settings(format="png", depth="uint8", source="linear")) == pytest.approx(0.5)
    assert export.estimate_clipping(data, settings(format="tiff", depth="float32", source="linear")) == 0.0
    assert export.estimate_clipping(data, settings(format="png", depth="uint8", source="stretched")) == 0.0


def test_normalizing_puts_the_lowest_and_highest_value_at_the_ends_of_the_range(tmp_path):
    data = np.array([[1000.0, 2000.0], [3000.0, 5000.0]], np.float32)
    out = read_png(export_image(tmp_path / "n", data, None, settings(format="png", depth="uint16", source="linear", scaling="normalize")).path)
    assert out[0, 0] == 0 and out[1, 1] == 65535 and out[0, 1] == round(65535 * 0.25)
    report = export_image(tmp_path / "n8", data, None, settings(format="png", depth="uint8", source="linear", scaling="normalize"))
    assert report.clipped == 0 and read_png(report.path).tolist() == [[0, 64], [128, 255]]
    floats = tifffile.imread(export_image(tmp_path / "nf", data, None, settings(format="tiff", depth="float32", source="linear", scaling="normalize")).path)
    assert floats.min() == 0.0 and floats.max() == 1.0


def test_float_files_take_the_values_as_they_are(tmp_path):
    data = np.array([[-5.5, 0.25], [1e6, 12345.678]], np.float32)
    assert np.array_equal(tifffile.imread(export_image(tmp_path / "f", data, None, settings(format="tiff", depth="float32", source="linear")).path), data)


def test_missing_pixels(tmp_path):
    data = np.array([[10.0, np.nan], [np.nan, 40.0]], np.float32)
    ints = export_image(tmp_path / "i", data, None, settings(format="png", depth="uint8", source="linear"))
    assert read_png(ints.path).tolist() == [[10, 0], [0, 40]] and ints.nan == 2 and any("없는 픽셀" in n for n in ints.notes)
    kept = fits.getdata(export_image(tmp_path / "k", data, None, settings(format="fits", depth="float32", source="linear")).path)
    assert np.isnan(kept[0, 1]) and np.isnan(kept[1, 0])  # FITS can hold them
    tif = export_image(tmp_path / "t", data, None, settings(format="tiff", depth="float32", source="linear"))
    assert tifffile.imread(tif.path).tolist() == [[10.0, 0.0], [0.0, 40.0]] and tif.nan == 2


def test_stretched_16_bit_fills_the_range(tmp_path):
    visible = np.array([[0.0, 0.5], [1.0, 0.25]], np.float32)
    out = read_png(export_image(tmp_path / "s", ramp(2, 2), None, settings(format="png", depth="uint16", source="stretched"), visible).path)
    assert out.tolist() == [[0, 32768], [65535, 16384]]


def test_a_stretched_export_needs_the_stretched_picture(tmp_path):
    with pytest.raises(ValueError, match="stretched picture"):
        export_image(tmp_path / "x", ramp(), None, settings(format="png", depth="uint8", source="stretched"))


# -- the stretch as numbers ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode, param", [("linear", 0.0), ("asinh", 50.0), ("mtf", 0.15)])
def test_the_float_stretch_is_the_8_bit_stretch_to_within_a_rounding_step(mode, param):
    rng = np.random.default_rng(2)
    image = rng.normal(4000, 300, (50, 70)).astype(np.float32)
    image[0, 0] = np.nan
    black, white = np.array([3500.0]), np.array([6000.0])
    eight = display.render(image, black, white, mode, np.array([param]))
    unit = display.stretch_unit(image, black, white, mode, np.array([param]))
    assert unit.shape == image.shape and unit.dtype == np.float32 and unit.min() >= 0 and unit.max() <= 1
    assert np.abs(np.floor(unit * 255 + 0.5) - eight).max() <= 1 and unit[0, 0] == 0  # NaN shows as black


def test_the_float_stretch_of_a_colour_image_keeps_its_planes():
    rgb = np.stack([np.linspace(0, 1000, 60).reshape(6, 10)] * 3).astype(np.float32)
    unit = display.stretch_unit(rgb, np.array([0.0, 0.0, 0.0]), np.array([1000.0, 500.0, 2000.0]), "linear", np.zeros(3))
    assert unit.shape == (3, 6, 10) and unit[1].max() == 1.0 and unit[2].max() == pytest.approx(0.5, abs=0.01)


# -- files and names -------------------------------------------------------------------------------------------


def test_the_extension_follows_the_format_and_any_folder_name_works(tmp_path):
    assert with_suffix("a/b", "png").as_posix() == "a/b.png"
    assert with_suffix("a/b.PNG", "png").name == "b.PNG" and with_suffix("a/b.jpeg", "jpeg").name == "b.jpeg"
    assert with_suffix("a/b.fits", "tiff").name == "b.fits.tif" or with_suffix("a/b.fits", "tiff").name.endswith(".tif")
    folder = tmp_path / "저장 폴더 🌌" / "하위"
    for fmt in export.FORMATS:
        depth = export.default_depth(fmt)
        report = export_image(folder / "은하 사진", ramp(), None, settings(format=fmt, depth=depth, source="linear"))
        assert report.path.exists() and report.path.parent == folder and report.path.name.startswith("은하 사진")


def test_defaults_per_format():
    assert export.default_depth("jpeg", "uint16") == "uint8" and export.default_depth("png", "uint16") == "uint16"
    assert export.default_depth("fits") == "float32" and export.default_depth("tiff") == "uint16"


def test_settings_and_shape_errors(tmp_path):
    for bad in (ExportSettings(format="bmp"), ExportSettings(source="x"), ExportSettings(scaling="x"), ExportSettings(jpeg_quality=0)):
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError, match="mono"):
        export_image(tmp_path / "x", np.zeros((2, 4, 4, 4), np.float32), None, settings(format="png", source="linear"))
    with pytest.raises(ValueError, match="mono"):
        export_image(tmp_path / "x", np.zeros((2, 4, 4), np.float32), None, settings(format="png", source="linear"))


def test_range_report_and_single_plane_cubes(tmp_path):
    data = np.array([[1.0, np.nan], [5.0, 3.0]], np.float32)
    assert export.range_report(data) == (1.0, 5.0, 1)
    cube = np.zeros((1, 4, 4), np.float32) + 7
    path = export_image(tmp_path / "one", cube, None, settings(format="png", depth="uint8", source="linear")).path
    assert np.array(Image.open(path)).shape == (4, 4)  # a one-plane cube is a mono picture
    buffer = io.BytesIO(path.read_bytes())
    assert Image.open(buffer).mode == "L"
