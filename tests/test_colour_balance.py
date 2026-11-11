import numpy as np
import pytest
from test_registration import render

from astrokit.colour import ColourSettings, balance_colour, sky_level, star_colour_gains
from astrokit.io import read_fits, write_fits
from astrokit.pipeline import task_colour

SHAPE = (400, 600)
SKY = np.array([3800.0, 6700.0, 3900.0])  # a raw colour-camera stack: green is far above red and blue
STAR = np.array([0.45, 1.0, 0.62])  # the sensor's response to a white star: weak red, weaker blue than green


def raw_stack(seed=1, sky=SKY, star=STAR, n=60, noise=15.0):
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(30, SHAPE[1] - 30, n), rng.uniform(30, SHAPE[0] - 30, n)])
    flux = np.exp(rng.uniform(np.log(6000), np.log(40000), n))
    planes = [render(xy, flux * star[c], shape=SHAPE, background=sky[c], noise=noise, seed=seed + c) for c in range(3)]
    return np.stack(planes).astype(np.float32), xy


def test_sky_level_ignores_stars():
    image, _ = raw_stack()
    for c in range(3):
        assert sky_level(image[c]) == pytest.approx(SKY[c], abs=3.0)


def test_star_gains_make_the_median_star_white():
    image, _ = raw_stack()
    gains, used = star_colour_gains(image)
    assert used >= 30 and gains[1] == 1.0
    assert gains[0] == pytest.approx(1 / STAR[0], rel=0.03) and gains[2] == pytest.approx(1 / STAR[2], rel=0.03)


def test_balancing_makes_sky_grey_and_stars_white():
    image, xy = raw_stack()
    result = balance_colour(image)
    out = result.corrected
    assert out.shape == image.shape and out.dtype == np.float32 and result.stars >= 30
    assert [sky_level(out[c]) for c in range(3)] == pytest.approx([SKY[1]] * 3, abs=3.0)  # all at green's level
    assert np.allclose(out[1], image[1])  # green is the reference and is not touched
    ratios = []
    for c in (0, 2):
        a, b = out[c] - SKY[1], out[1] - SKY[1]
        ratios.append(float(np.sum(a[b > 3000]) / np.sum(b[b > 3000])))
    assert ratios == pytest.approx([1.0, 1.0], abs=0.05)  # stars are neither red nor blue any more


def test_each_step_on_its_own():
    image, _ = raw_stack()
    only_sky = balance_colour(image, ColourSettings(neutralize=True, white_balance=False))
    assert only_sky.stars == 0 and np.all(only_sky.gains == 1.0)
    assert [sky_level(only_sky.corrected[c]) for c in range(3)] == pytest.approx([SKY[1]] * 3, abs=3.0)
    assert np.allclose(only_sky.corrected[0] - image[0], only_sky.sky[1] - only_sky.sky[0], atol=0.05)  # a pure offset
    only_white = balance_colour(image, ColourSettings(neutralize=False, white_balance=True))
    assert np.allclose(only_white.corrected[0], image[0] * only_white.gains[0], rtol=1e-5)  # a pure gain, sky untouched in kind


def test_errors_are_clear():
    image, _ = raw_stack()
    with pytest.raises(ValueError, match="RGB"):
        balance_colour(image[0])
    with pytest.raises(ValueError, match="at least one|choose"):
        balance_colour(image, ColourSettings(False, False))
    with pytest.raises(ValueError, match="needs at least"):
        balance_colour(np.full((3, 100, 100), 100.0, np.float32))  # no stars to measure


def test_task_writes_a_balanced_file(tmp_path):
    image, _ = raw_stack()
    source, output = tmp_path / "stack.fits", tmp_path / "stack_color.fits"
    write_fits(source, image, {"EXPTIME": 900.0})
    seen = []
    step = task_colour(source, ColourSettings(), output, progress=lambda *e: seen.append(e[0]))
    saved = read_fits(output)
    assert saved.data.shape == image.shape and saved.header["EXPTIME"] == 900.0
    assert "colour balance" in str(saved.header["HISTORY"]) and {"sky", "stars", "apply", "save"} <= set(seen)
    assert step.kind == "colour" and step.open_path == output and any("배율" in line for line in step.lines)
    with pytest.raises(ValueError, match="같은 파일"):
        task_colour(source, ColourSettings(), source)
    mono = tmp_path / "mono.fits"
    write_fits(mono, image[0])
    with pytest.raises(ValueError, match="컬러"):
        task_colour(mono, ColourSettings(), tmp_path / "x.fits")
