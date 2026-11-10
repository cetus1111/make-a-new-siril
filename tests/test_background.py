import time

import numpy as np
import pytest
from astropy.io import fits

from astrokit.background import BackgroundSettings, extract_background
from astrokit.io import read_fits, write_fits
from astrokit.jobs import TaskJob
from astrokit.pipeline import Cancelled, task_background

H, W = 600, 900
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
U, V = XX / W * 2 - 1, YY / H * 2 - 1


def sky_image(gradient, *, seed=0, nebula=True, stars=80, noise=5.0, level=1000.0):
    """Flat sky + `gradient` + noise, a big bright blob (the 'target') and some stars."""
    rng = np.random.default_rng(seed)
    image = level + gradient + rng.normal(0, noise, (H, W)).astype(np.float32)
    blob = np.zeros((H, W), np.float32)
    if nebula:
        blob = 300 * np.exp(-(((XX - 0.4 * W) / 90) ** 2 + ((YY - 0.55 * H) / 70) ** 2)).astype(np.float32)
        image += blob
    for _ in range(stars):
        x, y = rng.integers(10, W - 10), rng.integers(10, H - 10)
        window = (slice(y - 6, y + 7), slice(x - 6, x + 7))
        image[window] += 2000 * np.exp(-((XX[window] - x) ** 2 + (YY[window] - y) ** 2) / 3.0)
    return image.astype(np.float32), blob


def robust(values):
    """Noise level that ignores the stars: 1.4826 x MAD."""
    values = values[np.isfinite(values)]
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


POLY = (200 * U + 120 * V + 90 * U * V + 70 * U**2 - 50 * V**2).astype(np.float32)
AWAY = ((XX - 0.4 * W) ** 2 / 200**2 + (YY - 0.55 * H) ** 2 / 160**2) > 1  # the sky, away from the blob


def test_a_polynomial_gradient_is_removed_and_the_target_is_kept():
    image, blob = sky_image(POLY)
    result = extract_background(image)
    error = (result.background - result.sky_level[0]) - (POLY - np.median(POLY))
    assert error[AWAY].std() < 1.5  # the noise per pixel is 5: the surface is much better than a pixel
    flat = result.corrected - np.median(result.corrected)
    assert robust(flat[AWAY]) < 6.5  # what is left is the noise, not the gradient (span ~ 500)
    inside = ~AWAY
    assert abs(float((flat - blob)[inside].mean())) < 6  # the blob keeps its brightness (not eaten by the fit)
    assert result.used < result.total and result.used > 0.4 * result.total  # blob cells were rejected, the sky kept


def test_the_input_is_not_modified_and_the_sky_level_is_kept():
    image, _ = sky_image(POLY)
    before = image.copy()
    result = extract_background(image)
    assert np.array_equal(image, before) and result.corrected.dtype == np.float32
    assert abs(float(np.median(result.corrected[AWAY])) - result.sky_level[0]) < 3


def test_rbf_follows_a_local_glow_better_than_a_polynomial():
    glow = (400 * np.exp(-(((U + 1.0) / 0.5) ** 2 + ((V - 0.9) / 0.5) ** 2))).astype(np.float32)
    image, _ = sky_image(POLY + glow, seed=3)
    truth = (POLY + glow) - np.median(POLY + glow)

    def error(settings):
        result = extract_background(image, settings)
        return ((result.background - result.sky_level[0]) - truth)[AWAY].std()

    # a strict tolerance would treat the glow as a target and leave it in the picture; with room for it the
    # polynomial still cannot bend that far while the RBF can
    rbf = error(BackgroundSettings(model="rbf", tolerance=4))
    assert rbf < 0.6 * error(BackgroundSettings(model="polynomial", order=3, tolerance=4)) and rbf < 10


def test_dividing_removes_a_vignette():
    vignette = (1.0 - 0.35 * (U**2 + V**2)).astype(np.float32)
    rng = np.random.default_rng(5)
    image = (3000 * vignette + rng.normal(0, 10, (H, W))).astype(np.float32)
    result = extract_background(image, BackgroundSettings(correction="divide", order=2))
    centre, corner = result.corrected[250:350, 400:500].mean(), result.corrected[:60, :60].mean()
    assert abs(centre / corner - 1) < 0.01 and image[250:350, 400:500].mean() / image[:60, :60].mean() > 1.25


def test_empty_borders_are_skipped():
    image, _ = sky_image(POLY, seed=7)
    image[:, :150] = np.nan
    image[:40] = np.nan
    result = extract_background(image)
    assert np.isnan(result.corrected[:, :100]).all()  # nothing is invented where there was no data
    valid = np.isfinite(image)
    flat = result.corrected - np.nanmedian(result.corrected)
    assert robust(np.where(AWAY & valid, flat, np.nan)) < 7
    assert np.isfinite(result.background).all()


def test_colour_images_are_corrected_per_channel():
    planes = []
    for k, gradient in enumerate((POLY, -POLY, POLY * 0.5)):
        planes.append(sky_image(gradient, seed=10 + k, level=800.0 + 100 * k)[0])
    result = extract_background(np.stack(planes))
    assert result.corrected.shape == (3, H, W) and len(result.samples) == 3 and len(result.sky_level) == 3
    for plane, level in zip(result.corrected, (800, 900, 1000)):
        assert abs(float(np.median(plane[AWAY])) - level) < 60 and robust(plane[AWAY]) < 7


def test_a_flat_image_stays_flat():
    image = np.full((H, W), 500.0, np.float32)
    result = extract_background(image)
    assert np.allclose(result.corrected, 500.0, atol=1e-3)


def test_progress_reports_the_stages_in_order():
    image, _ = sky_image(POLY)
    seen = []
    extract_background(image, progress=lambda stage, done, total: seen.append(stage))
    order = [s for i, s in enumerate(seen) if i == 0 or s != seen[i - 1]]
    assert order == ["sample", "fit", "apply"]


def test_bad_settings_and_unusable_images_are_reported():
    image, _ = sky_image(POLY)
    for bad in (BackgroundSettings(model="spline"), BackgroundSettings(correction="mix"), BackgroundSettings(order=0),
                BackgroundSettings(grid=2), BackgroundSettings(tolerance=0)):
        with pytest.raises(ValueError):
            extract_background(image, bad)
    with pytest.raises(ValueError, match="2D"):
        extract_background(np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError, match="칸이"):
        extract_background(np.full((H, W), np.nan, np.float32))


def test_the_task_writes_the_cleaned_image_and_optionally_the_surface(tmp_path):
    image, _ = sky_image(POLY)
    source = tmp_path / "stack.fits"
    write_fits(source, image, {"OBJECT": "M31", "EXPTIME": 60.0})
    seen = []
    output = tmp_path / "cleaned" / "stack_bkg.fits"
    result = task_background(source, BackgroundSettings(), output, True, progress=lambda *a: seen.append(a[0]))
    surface = tmp_path / "cleaned" / "stack_bkg_background.fits"
    assert result.kind == "background" and result.outputs == [output, surface] and result.open_path == output
    cleaned = read_fits(output)
    assert cleaned.data.shape == (H, W) and cleaned.data.dtype == np.float32
    assert cleaned.header["OBJECT"] == "M31" and cleaned.header["ASKBGE"] == "polynomial subtract"
    assert "BZERO" not in cleaned.header and read_fits(surface).data.shape == (H, W)
    assert {"sample", "fit", "apply", "save"} <= set(seen)
    assert any("배경으로 쓴 칸" in line for line in result.lines)
    without = task_background(source, BackgroundSettings(), tmp_path / "plain.fits")
    assert without.outputs == [tmp_path / "plain.fits"] and not (tmp_path / "plain_background.fits").exists()


def test_the_task_reads_integer_images_and_refuses_to_overwrite_its_source(tmp_path):
    image, _ = sky_image(POLY)
    source = tmp_path / "raw.fits"
    fits.PrimaryHDU(np.clip(image, 0, 65535).astype(np.uint16)).writeto(source)
    result = task_background(source, BackgroundSettings(), tmp_path / "out.fits")
    assert read_fits(result.outputs[0]).data.dtype == np.float32
    with pytest.raises(ValueError, match="같은 파일"):
        task_background(source, BackgroundSettings(), source)


def test_the_task_can_be_cancelled(tmp_path):
    image, _ = sky_image(POLY)
    source = tmp_path / "stack.fits"
    write_fits(source, image)
    with pytest.raises(Cancelled):
        task_background(source, BackgroundSettings(), tmp_path / "x.fits", should_cancel=lambda: True)
    assert not (tmp_path / "x.fits").exists()


def test_the_task_runs_in_a_worker_process(tmp_path):
    image, _ = sky_image(POLY)
    source = tmp_path / "stack.fits"
    write_fits(source, image)
    output = tmp_path / "stack_bkg.fits"
    job = TaskJob("background", (source, BackgroundSettings(), output, False))
    job.start()
    events, deadline = [], time.monotonic() + 120
    while not job.finished and time.monotonic() < deadline:
        events += job.poll()
        time.sleep(0.05)
    assert events[-1][0] == "done" and events[-1][1].outputs == [output] and output.exists()
