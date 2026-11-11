"""Colour balance for a linear RGB stack: background neutralization and a star-based white balance.

A stack from a colour camera is not colour-balanced: the sensor sees much more green than red or blue
(the Bayer pattern has two green pixels per four) and the sky glow has its own colour, so the raw image
looks green. Two steps fix that without touching the image's structure:

- neutralization: every channel's sky level is lowered to the same level (the green one, which is left as it
  is), so empty sky is grey.
- white balance: red and blue are scaled so that the typical star is white. This assumes the stars in the
  field average out to white, which is a good approximation for a field with many stars, but it is not
  a photometric colour calibration against a star catalogue.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sep

from astrokit.registration import detect_stars

MIN_STARS = 10
_APERTURE = 4.0
_ANNULUS = (7.0, 11.0)


@dataclass
class ColourSettings:
    neutralize: bool = True
    white_balance: bool = True


@dataclass
class ColourResult:
    corrected: np.ndarray  # float32 (3, H, W)
    sky: np.ndarray  # sky level of each channel before the correction
    gains: np.ndarray  # factor applied to each channel's signal (green is 1)
    stars: int  # stars the white balance was measured on (0 if it was not done)


def sky_level(plane: np.ndarray) -> float:
    """Sky level of one channel: the median of the values within 3 robust sigmas, refined three times."""
    sample = plane[::4, ::4].ravel()
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("the image has no valid pixels")
    center = float(np.median(sample))
    for _ in range(3):
        spread = 1.4826 * float(np.median(np.abs(sample - center))) or 1.0
        center = float(np.median(sample[np.abs(sample - center) <= 3 * spread]))
    return center


def star_colour_gains(planes: np.ndarray) -> tuple[np.ndarray, int]:
    """Gains (R, G, B) that make the median star white, with green fixed at 1, and the stars used.

    Every star found in the green plane is measured in all three planes inside a small circle, minus the
    local sky from a ring around it. Stars that come out faint or negative in any channel are dropped.
    """
    stars = detect_stars(planes[1], max_stars=300)
    if len(stars) < MIN_STARS:
        raise ValueError(f"white balance needs at least {MIN_STARS} stars, found {len(stars)}")
    fluxes = []
    for plane in planes:
        data = np.ascontiguousarray(plane, dtype=np.float32)
        flux, _, flag = sep.sum_circle(data, stars[:, 0], stars[:, 1], _APERTURE, bkgann=_ANNULUS, subpix=0)
        fluxes.append(np.where(flag == 0, flux, np.nan))
    r, g, b = fluxes
    good = np.isfinite(r) & np.isfinite(g) & np.isfinite(b) & (r > 0) & (g > 0) & (b > 0)
    if good.sum() < MIN_STARS:
        raise ValueError(f"white balance needs at least {MIN_STARS} measurable stars, found {int(good.sum())}")
    ratio_r, ratio_b = np.median(r[good] / g[good]), np.median(b[good] / g[good])
    return np.array([1.0 / ratio_r, 1.0, 1.0 / ratio_b]), int(good.sum())


def balance_colour(
    image: np.ndarray,
    settings: ColourSettings | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> ColourResult:
    """Neutralize the sky and/or white-balance a linear (3, H, W) image; returns a new float32 array."""
    settings = settings or ColourSettings()
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("colour balance needs an RGB image of shape (3, H, W)")
    if not (settings.neutralize or settings.white_balance):
        raise ValueError("choose neutralization, white balance or both")
    report = progress or (lambda *_: None)
    planes = np.asarray(image, dtype=np.float32)

    report("sky", 0, 3)
    sky = np.array([sky_level(p) for p in planes])
    report("sky", 3, 3)

    gains, stars = np.ones(3), 0
    if settings.white_balance:
        report("stars", 0, 1)
        gains, stars = star_colour_gains(planes)  # the ring around each star removes the sky, so no neutralizing first
        report("stars", 1, 1)

    # sky of the result: neutralized = green's own level in every channel; otherwise each keeps its (scaled) level
    pedestal = np.full(3, sky[1]) if settings.neutralize else sky * gains
    report("apply", 0, 3)
    out = np.empty_like(planes)
    for c in range(3):
        out[c] = (planes[c] - np.float32(sky[c])) * np.float32(gains[c]) + np.float32(pedestal[c])
        report("apply", c + 1, 3)
    return ColourResult(out, sky, gains, stars)
