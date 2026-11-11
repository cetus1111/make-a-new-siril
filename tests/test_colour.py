"""One-shot-colour (Bayer) frames: calibrated as mosaics, debayered, registered and stacked per colour."""

import numpy as np
import pytest
from astropy.io import fits
from test_registration import render, similarity
from test_stacking import SHAPE, make_field

from astrokit.debayer import PATTERNS
from astrokit.io import read_fits, write_fits
from astrokit.registration import _apply
from astrokit.stacking import register_files, stack_aligned, stack_lights

SKY = np.array([300.0, 500.0, 400.0])  # sky level of the red, green and blue planes
STAR_COLOUR = np.array([1.0, 0.8, 0.5])  # a reddish star: red brightest, blue faintest
NOISE = 12.0


def mosaic_from_planes(planes, pattern):
    out = np.empty(planes.shape[1:], np.float32)
    for py in (0, 1):
        for px in (0, 1):
            out[py::2, px::2] = planes["RGB".index(pattern[2 * py + px])][py::2, px::2]
    return out


def make_colour_frames(tmp_path, n=8, pattern="RGGB", *, noise=NOISE, header_pattern=True, seed=10, name="c"):
    """Mosaic frames of one coloured sky, each shifted and rotated by a known matrix (frame -> sky)."""
    xy, flux = make_field()
    rng = np.random.default_rng(seed)
    paths, matrices = [], []
    for i in range(n):
        matrix = similarity(rng.uniform(-0.3, 0.3), 1.0, rng.uniform(-25, 25), rng.uniform(-25, 25))
        position = _apply(np.linalg.inv(matrix), xy)
        planes = np.stack([
            render(position, flux * STAR_COLOUR[c], shape=SHAPE, background=SKY[c], noise=noise, seed=100 * (c + 1) + i)
            for c in range(3)
        ])
        path = tmp_path / f"{name}{i:02d}.fits"
        write_fits(path, np.rint(mosaic_from_planes(planes, pattern)).clip(0, 65535).astype(np.uint16),
                   {"BAYERPAT": pattern} if header_pattern else None)
        paths.append(path)
        matrices.append(matrix)
    return paths, matrices, xy, flux


def star_flux(plane, x, y, radius=6):
    """Sum inside a circle minus the median of the surrounding ring."""
    yy, xx = np.mgrid[0:plane.shape[0], 0:plane.shape[1]]
    d = np.hypot(xx - x, yy - y)
    ring = np.nanmedian(plane[(d > 10) & (d < 14)])
    return float(np.nansum(plane[d <= radius] - ring))


def bright_stars(matrices, xy, flux, reference, count=12):
    order = np.argsort(flux)[::-1]
    position = _apply(np.linalg.inv(matrices[reference]), xy)
    h, w = SHAPE
    nearest = np.array([np.sort(np.hypot(*(position - p).T))[1] for p in position])  # a close pair would be counted twice
    keep = [i for i in order if 30 < position[i, 0] < w - 30 and 30 < position[i, 1] < h - 30 and nearest[i] > 25][:count]
    return position[keep], flux[keep]


@pytest.fixture(scope="module")
def colour_set(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("colour")
    return make_colour_frames(tmp), tmp


def test_stack_is_colour_and_keeps_star_colours(colour_set):
    (paths, matrices, xy, flux), _ = colour_set
    result = stack_lights(paths, bayer="RGGB", auto_winsorize=False)
    assert result.data.shape == (3,) + SHAPE and result.data.dtype == np.float32
    assert len(result.used) == len(paths) and "BAYERPAT" not in result.header
    assert result.header["CTYPE3"] == "RGB" and "debayer=RGGB" in str(result.header["HISTORY"])
    position, true_flux = bright_stars(matrices, xy, flux, result.reference)
    for (x, y), f in zip(position, true_flux):
        r, g, b = (star_flux(result.data[c], x, y) for c in range(3))
        assert r / f == pytest.approx(STAR_COLOUR[0], rel=0.04)
        assert g / f == pytest.approx(STAR_COLOUR[1], rel=0.04)
        assert b / f == pytest.approx(STAR_COLOUR[2], rel=0.04)


def test_sky_has_no_mosaic_pattern_left(colour_set):
    """Stacking the mosaic as mono left a checkerboard; per colour the four pixel phases must agree."""
    (paths, *_), _ = colour_set
    result = stack_lights(paths, bayer="RGGB", auto_winsorize=False)
    for c in range(3):
        patch = result.data[c, 8:48, 8:48]
        assert abs(np.nanmean(patch) - SKY[c]) < 3.0
        phases = [np.nanmean(patch[py::2, px::2]) for py in (0, 1) for px in (0, 1)]
        assert max(phases) - min(phases) < 4.0
    mono = stack_lights(paths, auto_winsorize=False).data[8:48, 8:48]  # the old behaviour, for contrast
    mono_phases = [np.nanmean(mono[py::2, px::2]) for py in (0, 1) for px in (0, 1)]
    assert max(mono_phases) - min(mono_phases) > 4.0


@pytest.mark.parametrize("pattern", ["GRBG", "BGGR"])
def test_other_patterns(tmp_path, pattern):
    paths, matrices, xy, flux = make_colour_frames(tmp_path, n=6, pattern=pattern)
    result = stack_lights(paths, bayer="auto", auto_winsorize=False)  # the pattern comes from the headers
    position, true_flux = bright_stars(matrices, xy, flux, result.reference, count=6)
    for (x, y), f in zip(position, true_flux):
        assert star_flux(result.data[0], x, y) / f == pytest.approx(STAR_COLOUR[0], rel=0.05)
        assert star_flux(result.data[2], x, y) / f == pytest.approx(STAR_COLOUR[2], rel=0.05)


def test_default_stays_monochrome_and_off_ignores_the_header(colour_set):
    (paths, *_), _ = colour_set
    assert stack_lights(paths, auto_winsorize=False).data.shape == SHAPE
    assert stack_lights(paths, bayer="off", auto_winsorize=False).data.shape == SHAPE
    assert PATTERNS  # (the names accepted by `bayer`)


def test_auto_without_a_header_is_monochrome(tmp_path):
    paths, *_ = make_colour_frames(tmp_path, n=6, header_pattern=False)
    assert stack_lights(paths, bayer="auto", auto_winsorize=False).data.shape == SHAPE
    assert stack_lights(paths, bayer="RGGB", auto_winsorize=False).data.shape == (3,) + SHAPE  # forced by hand


def test_strips_give_the_same_image_as_one_block(colour_set):
    """Each strip debayers its own rows plus a margin, so the strip size must not change the result."""
    (paths, *_), _ = colour_set
    whole = stack_lights(paths, bayer="RGGB", reference=3, auto_winsorize=False).data
    thin = stack_lights(paths, bayer="RGGB", reference=3, auto_winsorize=False,
                        max_strip_bytes=len(paths) * 3 * SHAPE[1] * 4 * 7).data  # 7 rows per strip
    both = np.isfinite(whole) & np.isfinite(thin)
    assert both.mean() > 0.9 and np.abs(whole[both] - thin[both]).max() < 1e-3


def test_step_by_step_equals_one_pass(colour_set, tmp_path):
    (paths, *_), _ = colour_set
    one = stack_lights(paths, bayer="auto", reference=3, auto_winsorize=False)
    registered = register_files(paths, tmp_path / "reg", reference=3, bayer="auto")
    first = read_fits(registered.outputs[0])
    assert first.data.shape == (3,) + SHAPE and "BAYERPAT" not in first.header and "ASKLOC1" in first.header
    two = stack_aligned(registered.outputs, reference=registered.outputs.index(registered.reference_output),
                        auto_winsorize=False)
    assert two.data.shape == (3,) + SHAPE
    both = np.isfinite(one.data) & np.isfinite(two.data)
    assert both.mean() > 0.9
    assert np.abs(one.data[both] - two.data[both]).max() < 0.5  # same normalization, same warp: float rounding only


def test_calibration_happens_on_the_mosaic(tmp_path):
    """A dark with a different level per colour site, subtracted before demosaicing, leaves clean planes."""
    paths, *_ = make_colour_frames(tmp_path, n=6, noise=4.0)
    dark = np.zeros(SHAPE, np.float32)
    levels = {"RGGB": [[100.0, 40.0], [40.0, 160.0]]}["RGGB"]
    for py in (0, 1):
        for px in (0, 1):
            dark[py::2, px::2] = levels[py][px]
    for p in paths:
        data = read_fits(p).data.astype(np.float32) + dark
        write_fits(p, np.rint(data).astype(np.uint16), {"BAYERPAT": "RGGB"})
    result = stack_lights(paths, bayer="RGGB", dark=dark, auto_winsorize=False)
    for c in range(3):
        assert abs(np.nanmean(result.data[c, 8:48, 8:48]) - SKY[c]) < 3.0


def test_already_debayered_colour_files_can_be_stacked(colour_set, tmp_path):
    (paths, *_), _ = colour_set
    registered = register_files(paths, tmp_path / "reg2", reference=3, bayer="auto").outputs
    # feed the colour files back in as light frames: they are registered again (nothing to fix) and stacked
    result = stack_lights(registered, auto_winsorize=False)
    assert result.data.shape == (3,) + SHAPE and len(result.used) == len(paths)


def test_exposure_is_still_summed_for_colour(tmp_path):
    paths, *_ = make_colour_frames(tmp_path, n=6)
    for p in paths:
        with fits.open(p, mode="update") as hdul:
            hdul[0].header["EXPTIME"] = 20.0
    header = stack_lights(paths, bayer="auto", auto_winsorize=False).header
    assert header["EXPTIME"] == pytest.approx(120.0) and header["STACKCNT"] == 6


def test_unknown_pattern_is_an_error(colour_set):
    (paths, *_), _ = colour_set
    with pytest.raises(ValueError, match="Bayer pattern"):
        stack_lights(paths, bayer="XXXX")


def make_flats(tmp_path, n=4, gains=(0.6, 1.0, 0.8), pattern="RGGB", header=True):
    """Flat frames of a coloured lamp: each colour's pixels read a different level, plus mild vignetting."""
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    vignette = 1.0 - 0.25 * (((xx - SHAPE[1] / 2) / SHAPE[1]) ** 2 + ((yy - SHAPE[0] / 2) / SHAPE[0]) ** 2)
    planes = np.stack([20000.0 * g * vignette for g in gains]).astype(np.float32)
    rng = np.random.default_rng(5)
    paths = []
    for i in range(n):
        mosaic = mosaic_from_planes(planes, pattern) + rng.normal(0, 20, SHAPE)
        path = tmp_path / f"flat{i}.fits"
        write_fits(path, np.rint(mosaic).astype(np.uint16), {"BAYERPAT": pattern} if header else None)
        paths.append(path)
    return paths


def test_master_flat_keeps_the_colour_balance_of_the_lights(tmp_path):
    from astrokit.calibration import make_master_flat

    paths = make_flats(tmp_path)
    flat = make_master_flat(paths).data  # BAYERPAT present: every CFA phase is normalized on its own
    for py in (0, 1):
        for px in (0, 1):
            assert flat[py::2, px::2].mean() == pytest.approx(1.0, abs=1e-3)
    plain = make_master_flat(paths, equalize_cfa=False).data  # without it the lamp colour leaks into the lights
    assert plain[0::2, 0::2].mean() < 0.8 < 1.1 < plain[0::2, 1::2].mean() * 1.3
    assert abs(plain[0::2, 0::2].mean() - plain[0::2, 1::2].mean()) > 0.2
    (tmp_path / "nohdr").mkdir()
    mono = make_master_flat(make_flats(tmp_path / "nohdr", header=False)).data
    assert abs(mono[0::2, 0::2].mean() - mono[0::2, 1::2].mean()) > 0.2  # no BAYERPAT: left alone


def test_pipeline_end_to_end_gives_a_colour_file(tmp_path):
    from astrokit.pipeline import PipelineInputs, PipelineSettings, run_pipeline, task_register, task_stack

    paths, matrices, xy, flux = make_colour_frames(tmp_path, n=8)
    flats = make_flats(tmp_path)
    inputs = PipelineInputs(lights=paths, flats=flats)
    result = run_pipeline(inputs, PipelineSettings(auto_winsorize=False), tmp_path / "out" / "stack.fits")
    assert result.shape == (3,) + SHAPE
    stack = read_fits(result.output)
    assert stack.data.shape == (3,) + SHAPE and "BAYERPAT" not in stack.header
    position, true_flux = bright_stars(matrices, xy, flux, result.reference, count=5)
    ratios = np.array([[star_flux(stack.data[c], x, y) / f for c in range(3)] for (x, y), f in zip(position, true_flux)])
    # the flat (equalized per colour) must not have changed the colours; the reference's flat vignetting is
    # divided out of the lights but the stars were rendered without it, so allow the vignette's few percent
    assert np.allclose(ratios.mean(axis=0) / ratios.mean(axis=0)[1], STAR_COLOUR / STAR_COLOUR[1], rtol=0.05)

    settings = PipelineSettings(auto_winsorize=False)
    step = task_register(paths, settings, tmp_path / "steps")
    assert read_fits(step.outputs[0]).data.shape == (3,) + SHAPE
    final = task_stack(step.outputs, settings, tmp_path / "steps" / "stack.fits")
    assert any("컬러 RGB" in line for line in final.lines)
    assert read_fits(tmp_path / "steps" / "stack.fits").data.shape == (3,) + SHAPE

    off = run_pipeline(PipelineInputs(lights=paths), PipelineSettings(bayer="off", auto_winsorize=False),
                       tmp_path / "off" / "stack.fits")
    assert off.shape == SHAPE
