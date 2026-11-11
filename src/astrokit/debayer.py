"""Demosaicing of one-shot-colour (Bayer) frames.

Calibration, registration and stacking all work on planar colour (3, H, W) float32 arrays, so a
mosaic is turned into one by `debayer` after it has been calibrated: dark and flat are pixel-wise
and belong to the mosaic, but warping a mosaic would mix red, green and blue samples.

The interpolation is the gradient-corrected linear filter of Malvar, He and Cutler (2004): each
missing colour is a bilinear estimate plus a correction from the other colours' second derivative.
It is a fixed 5x5 convolution, so it is fast on the CPU, keeps stars sharper than plain bilinear
interpolation and has no data-dependent decisions (the output at a pixel depends only on the 5x5
neighbourhood, which is what lets `debayer` be applied to a strip of rows and cropped).
"""

from __future__ import annotations

import cv2
import numpy as np

PATTERNS = ("RGGB", "GRBG", "GBRG", "BGGR")

# 5x5 filters (divided by 8): green at a red/blue pixel; red/blue at a green pixel whose red/blue
# neighbours are left and right (the transpose handles up and down); red at blue and blue at red.
_G_AT_RB = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8
_RB_AT_G_SIDE = np.array([[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]], np.float32) / 8
_RB_AT_G_UPDOWN = np.ascontiguousarray(_RB_AT_G_SIDE.T)
_RB_AT_BR = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8


def bayer_pattern(header, setting: str | None = "auto") -> str | None:
    """The mosaic pattern to use for a frame with this FITS `header`, or None for a monochrome frame.

    setting: "auto" reads BAYERPAT (shifted by XBAYROFF / YBAYROFF when present), "off" or None means
    monochrome, and a pattern name (RGGB, GRBG, GBRG, BGGR) forces it. The pattern describes the pixels
    in the order they are stored: the first letter is the pixel at row 0, column 0.
    """
    if setting is None or str(setting).lower() == "off":
        return None
    if str(setting).lower() != "auto":
        pattern = str(setting).strip().upper()
        if pattern not in PATTERNS:
            raise ValueError(f"Bayer pattern must be one of {PATTERNS}, 'auto' or 'off', not {setting!r}")
        return pattern
    value = header.get("BAYERPAT") if header is not None else None
    pattern = str(value).strip().upper() if value else ""
    if pattern not in PATTERNS:
        return None
    try:
        dx, dy = int(header.get("XBAYROFF", 0)) % 2, int(header.get("YBAYROFF", 0)) % 2
    except (TypeError, ValueError):
        dx = dy = 0
    return shift_pattern(pattern, dy, dx)


def shift_pattern(pattern: str, dy: int, dx: int = 0) -> str:
    """The pattern seen from a pixel `dy` rows and `dx` columns below/right of the origin."""
    rows = [pattern[:2], pattern[2:]]
    rows = rows[dy % 2:] + rows[:dy % 2]
    rows = [r[dx % 2:] + r[:dx % 2] for r in rows]
    return "".join(rows)


def debayer(mosaic: np.ndarray, pattern: str) -> np.ndarray:
    """Demosaic a (H, W) mosaic into float32 (3, H, W) planes in R, G, B order.

    `pattern` describes the pixels at the top-left corner of `mosaic`. Values are not clipped:
    calibrated frames can be negative, and the filter can overshoot next to a bright star.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"Bayer pattern must be one of {PATTERNS}")
    raw = np.ascontiguousarray(mosaic, dtype=np.float32)
    if raw.ndim != 2 or min(raw.shape) < 4:
        raise ValueError("a mosaic must be 2D and at least 4 pixels in each direction")

    def convolve(kernel: np.ndarray) -> np.ndarray:
        return cv2.filter2D(raw, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    at_g, side, updown, diagonal = convolve(_G_AT_RB), convolve(_RB_AT_G_SIDE), convolve(_RB_AT_G_UPDOWN), convolve(_RB_AT_BR)
    out = np.empty((3, *raw.shape), np.float32)
    index = {"R": 0, "G": 1, "B": 2}
    for py in (0, 1):
        for px in (0, 1):
            here = pattern[2 * py + px]
            sl = (slice(py, None, 2), slice(px, None, 2))
            if here == "G":
                beside = pattern[2 * py + (1 - px)]  # the neighbour left/right is red or blue
                out[(1, *sl)] = raw[sl]
                out[(index[beside], *sl)] = side[sl]
                out[(2 - index[beside], *sl)] = updown[sl]
            else:
                out[(index[here], *sl)] = raw[sl]
                out[(1, *sl)] = at_g[sl]
                out[(2 - index[here], *sl)] = diagonal[sl]
    return out
