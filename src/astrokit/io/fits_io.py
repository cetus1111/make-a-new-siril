"""FITS image I/O on top of astropy.

Integer data is kept as-is (16-bit unsigned FITS stays uint16). Color cubes keep the FITS
layout (C, H, W), matching the SER reader.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits


@dataclass
class FitsImage:
    data: np.ndarray
    header: fits.Header

    @property
    def bayer_pattern(self) -> str | None:
        pattern = self.header.get("BAYERPAT")
        return str(pattern).strip().upper() if pattern else None


_IMAGE_HDUS = (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)


def read_fits(path: str | Path, hdu: int | None = None) -> FitsImage:
    """Read an image HDU (the first one with 2D+ data unless `hdu` is given) fully into memory.

    memmap is off because astropy cannot memory-map BZERO-scaled data, which is every uint16 FITS.
    A SER file gives its middle frame, a frame reference ('video.ser|12', see `astrokit.io.sources`) that frame.
    """
    from astrokit.io.sources import is_ser, read_ser_image

    if hdu is None and is_ser(path):
        return read_ser_image(path)
    with fits.open(path, memmap=False) as hdul:
        if hdu is None:
            for i, candidate in enumerate(hdul):
                if isinstance(candidate, _IMAGE_HDUS) and candidate.data is not None and candidate.data.ndim >= 2:
                    hdu = i
                    break
            else:
                raise ValueError(f"no image data found in {path}")
        target = hdul[hdu]
        data = np.asarray(target.data)
        data = data.astype(data.dtype.newbyteorder("="))
        return FitsImage(data=data, header=target.header.copy())


def write_fits(path: str | Path, data: np.ndarray, header: fits.Header | dict | None = None,
               overwrite: bool = True) -> None:
    hdr = fits.Header(header) if header is not None else None
    fits.PrimaryHDU(data=np.ascontiguousarray(data), header=hdr).writeto(path, overwrite=overwrite)
