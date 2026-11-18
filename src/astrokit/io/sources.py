"""SER videos as frame sources: every frame of a SER file can be used wherever a FITS image can.

A frame of a SER file is named by a *frame reference*, the file path followed by ``|`` and the frame number
(0-based): ``C:/sun/13_27_42.ser|12``. A ``|`` cannot be part of a Windows file name, so a reference never clashes
with a real file, and it is an ordinary `pathlib.Path` that every function taking frame paths can carry around.
`read_fits` (and the readers behind calibration and stacking) understand references, a bare ``.ser`` path stands
for the video's middle frame, and `expand_frames` turns a list of files (FITS and SER mixed) into a list of
single frames.

The header of a frame is made up like a FITS header: instrument, observer, Bayer pattern, time of the frame, and
``ROWORDER = TOP-DOWN`` because a SER frame stores its top row first (the viewer flips FITS images unless told so).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrokit.io.ser_io import HEADER_SIZE, SerReader, _parse_header, ticks_to_datetime

SER_SUFFIX = ".ser"
SEPARATOR = "|"
_BAYER_FITS = {"RGGB", "GRBG", "GBRG", "BGGR"}  # the patterns a FITS BAYERPAT header can carry here


def is_ser(path: str | Path) -> bool:
    """A SER file or a reference to one of its frames."""
    return split_ref(path)[0].suffix.lower() == SER_SUFFIX


def split_ref(path: str | Path) -> tuple[Path, int | None]:
    """('video.ser', 12) for 'video.ser|12'; (path, None) for anything else."""
    text = str(path)
    head, sep, tail = text.rpartition(SEPARATOR)
    if sep and tail.isdigit() and Path(head).suffix.lower() == SER_SUFFIX:
        return Path(head), int(tail)
    return Path(text), None


def frame_ref(path: str | Path, index: int) -> Path:
    return Path(f"{path}{SEPARATOR}{index}")


def frame_name(path: str | Path) -> str:
    """A name for output files made from this frame: 'video_f000012' for a SER frame, the file's stem otherwise."""
    base, index = split_ref(path)
    return base.stem if index is None else f"{base.stem}_f{index:06d}"


# -- one open reader per file ----------------------------------------------------------------------------------------

_readers: dict[str, tuple[tuple[int, int], SerReader]] = {}
_lock = threading.Lock()
_MAX_OPEN = 6


def open_reader(path: str | Path) -> SerReader:
    """The (shared) reader of a SER file; a file that changed on disk is opened again."""
    base = split_ref(path)[0]
    stat = base.stat()
    key = (stat.st_size, stat.st_mtime_ns)
    with _lock:
        cached = _readers.get(str(base))
        if cached is not None and cached[0] == key:
            return cached[1]
        reader = SerReader(base)
        _readers[str(base)] = (key, reader)
        while len(_readers) > _MAX_OPEN:  # the oldest go; a reader still in use stays valid (its memmap lives on)
            _readers.pop(next(iter(_readers)))
        return reader


def close_readers() -> None:
    """Let go of every open SER file (so that it can be moved or deleted)."""
    with _lock:
        for _, reader in _readers.values():
            reader.close()
        _readers.clear()


def frame_count(path: str | Path) -> int:
    """How many frames a SER file holds (only the header is read, so the file stays free to be moved or deleted)."""
    base = split_ref(path)[0]
    with open(base, "rb") as f:
        header = _parse_header(f.read(HEADER_SIZE))
    available = (base.stat().st_size - HEADER_SIZE) // header.frame_nbytes
    return min(header.frame_count, available)


# -- frames ---------------------------------------------------------------------------------------------------------


def expand_frames(paths: Iterable[str | Path], *, start: int = 0, stop: int | None = None, step: int = 1) -> list[Path]:
    """The single frames behind a list of files: a SER file becomes one reference per frame, anything else stays.

    start / stop / step choose frames of every SER file (Python slice rules); references are kept as given.
    """
    if step < 1:
        raise ValueError("step must be at least 1")
    out: list[Path] = []
    for entry in map(Path, paths):
        base, index = split_ref(entry)
        if base.suffix.lower() != SER_SUFFIX or index is not None:
            out.append(entry)
            continue
        count = frame_count(base)
        out += [frame_ref(base, i) for i in range(*slice(start, stop, step).indices(count))]
    return out


def count_frames(paths: Iterable[str | Path]) -> int:
    """How many single frames `expand_frames(paths)` would give (without building the list)."""
    total = 0
    for entry in map(Path, paths):
        base, index = split_ref(entry)
        total += frame_count(base) if base.suffix.lower() == SER_SUFFIX and index is None else 1
    return total


def _ascii(text: str) -> str:
    """FITS header values are plain ASCII: other characters (a Korean observer name) become '?'."""
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in text)


def ser_header(reader: SerReader, index: int | None = None) -> fits.Header:
    """A FITS-style header describing a SER file (and, with `index`, one of its frames)."""
    h = reader.header
    header = fits.Header()
    header["ROWORDER"] = ("TOP-DOWN", "SER frames store the top row first")
    if h.instrument:
        header["INSTRUME"] = _ascii(h.instrument)
    if h.telescope:
        header["TELESCOP"] = _ascii(h.telescope)
    if h.observer:
        header["OBSERVER"] = _ascii(h.observer)
    if h.bayer_pattern in _BAYER_FITS:
        header["BAYERPAT"] = (h.bayer_pattern, "Bayer pattern as stored (top row first)")
    header["SERFILE"] = (_ascii(reader.path.name), "the SER video this frame comes from")
    header["SERDEPTH"] = (h.pixel_depth, "bits per pixel in the SER file")
    header["SERFRAMS"] = (len(reader), "frames in the SER file")
    if index is not None:
        header["SERFRAME"] = (index + 1, "frame number in the SER file (from 1)")
    ticks = reader.timestamps_ticks()
    when = None
    if ticks is not None and len(reader):
        when = ticks_to_datetime(int(ticks[(index if index is not None else 0) % len(reader)]))
    elif h.datetime_utc:
        when = ticks_to_datetime(h.datetime_utc)
    if when is not None and when.year > 1:
        header["DATE-OBS"] = (when.strftime("%Y-%m-%dT%H:%M:%S.%f"), "UTC time of the frame" if index is not None else "UTC start of the video")
    return header


def read_ser_image(path: str | Path):
    """A frame of a SER file as a `FitsImage` (a bare file path gives the middle frame)."""
    from astrokit.io.fits_io import FitsImage

    base, index = split_ref(path)
    reader = open_reader(base)
    if len(reader) == 0:
        raise ValueError(f"{base.name}: the SER file has no frames")
    if index is None:
        index = len(reader) // 2
    return FitsImage(data=reader.read_frame(index), header=ser_header(reader, index))


def read_header(path: str | Path) -> fits.Header:
    """The header of a FITS file, or the made-up header of a SER file or frame (only the header is read)."""
    base, index = split_ref(path)
    if base.suffix.lower() == SER_SUFFIX:
        return ser_header(open_reader(base), index)
    return fits.getheader(base)


def frame_rows(path: str | Path, y0: int, y1: int) -> np.ndarray:
    """Rows y0..y1 of a SER frame as (rows, W) or (3, rows, W)."""
    base, index = split_ref(path)
    if index is None:
        raise ValueError(f"{base.name}: a frame number is needed")
    return open_reader(base).read_rows(index, y0, y1)


def total_size_note(paths: Sequence[str | Path]) -> str:
    """'3 files, 2,400 frames' for the lists in the panels."""
    return f"{len(paths)}개 파일, {count_frames(paths):,}프레임"
