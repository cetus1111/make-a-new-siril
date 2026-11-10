"""Small synthetic datasets (bias, dark, flat, shifted lights) shared by the pipeline, job and panel tests."""

import numpy as np
from test_registration import render, similarity
from test_stacking import SHAPE, make_field, to_uint16

from astrokit.io import write_fits
from astrokit.registration import _apply


def make_dataset(folder, n_lights=8, n_bias=4, n_dark=4, n_flat=4, noise=10.0, seed=3):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    flat = (1.0 - 0.3 * (((yy - 250) / 250) ** 2 + ((xx - 400) / 400) ** 2) / 2).astype(np.float32)
    flat /= flat.mean()
    bias = np.full(SHAPE, 100.0, np.float32)
    dark = bias + 50.0
    dark[100, 100:110] += 3000

    def save(kind, i, image):
        path = folder / f"{kind}_{i:02d}.fits"
        write_fits(path, to_uint16(image))
        return path

    biases = [save("Bias", i, bias + rng.normal(0, 5, SHAPE)) for i in range(n_bias)]
    darks = [save("Dark", i, dark + rng.normal(0, 5, SHAPE)) for i in range(n_dark)]
    flats = [save("Flat", i, 20000 * flat * (1 + 0.01 * i) + bias + rng.normal(0, 20, SHAPE)) for i in range(n_flat)]
    xy, flux = make_field()
    lights, matrices = [], []
    for i in range(n_lights):
        matrix = similarity(rng.uniform(-0.3, 0.3), 1.0, rng.uniform(-25, 25), rng.uniform(-25, 25))
        sky = render(_apply(np.linalg.inv(matrix), xy), flux, shape=SHAPE, background=200.0, noise=noise, seed=100 + i)
        lights.append(save("Light", i, sky * flat + dark))
        matrices.append(matrix)
    return dict(lights=lights, darks=darks, flats=flats, biases=biases, matrices=matrices, xy=xy, flux=flux, flat=flat)
