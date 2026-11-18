"""SER video files (Grischa Hahn spec v3).

Frames are returned as plain ndarrays: mono/Bayer as (H, W), color as (C, H, W) in RGB order.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import IntEnum
from pathlib import Path

import numpy as np

HEADER_SIZE = 178
FILE_ID = b"LUCAM-RECORDER"
_HEADER_STRUCT = struct.Struct("<14s7i40s40s40sqq")
assert _HEADER_STRUCT.size == HEADER_SIZE
_EPOCH = datetime(1, 1, 1)


class SerColor(IntEnum):
    MONO = 0
    BAYER_RGGB = 8
    BAYER_GRBG = 9
    BAYER_GBRG = 10
    BAYER_BGGR = 11
    BAYER_CYYM = 16
    BAYER_YCMY = 17
    BAYER_YMCY = 18
    BAYER_MYYC = 19
    RGB = 100
    BGR = 101


_BAYER_NAMES = {
    SerColor.BAYER_RGGB: "RGGB",
    SerColor.BAYER_GRBG: "GRBG",
    SerColor.BAYER_GBRG: "GBRG",
    SerColor.BAYER_BGGR: "BGGR",
    SerColor.BAYER_CYYM: "CYYM",
    SerColor.BAYER_YCMY: "YCMY",
    SerColor.BAYER_YMCY: "YMCY",
    SerColor.BAYER_MYYC: "MYYC",
}


def ticks_to_datetime(ticks: int) -> datetime:
    """SER timestamps count 100 ns ticks since 0001-01-01 (UTC)."""
    return _EPOCH + timedelta(microseconds=ticks // 10)


def datetime_to_ticks(dt: datetime) -> int:
    delta = dt.replace(tzinfo=None) - _EPOCH
    return (delta.days * 86400 + delta.seconds) * 10_000_000 + delta.microseconds * 10


def _decode(raw: bytes) -> str:
    """A 40-byte text field: UTF-8 (what `_encode` writes, so Korean names survive), else Latin-1 from older writers."""
    text = raw.split(b"\0", 1)[0]
    try:
        return text.decode("utf-8").strip()
    except UnicodeDecodeError:
        return text.decode("latin-1").strip()


def _encode(text: str) -> bytes:
    """Text for a 40-byte field as UTF-8, cut at a character boundary (plain ASCII is unchanged)."""
    return text.encode("utf-8")[:40].decode("utf-8", errors="ignore").encode("utf-8")


@dataclass(frozen=True)
class SerHeader:
    file_id: str
    lu_id: int
    color_id: int
    little_endian: bool
    width: int
    height: int
    pixel_depth: int
    frame_count: int
    observer: str
    instrument: str
    telescope: str
    datetime_local: int
    datetime_utc: int

    @property
    def planes(self) -> int:
        return 3 if self.color_id in (SerColor.RGB, SerColor.BGR) else 1

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.pixel_depth <= 8 else 2

    @property
    def frame_nbytes(self) -> int:
        return self.width * self.height * self.planes * self.bytes_per_sample

    @property
    def bayer_pattern(self) -> str | None:
        try:
            return _BAYER_NAMES.get(SerColor(self.color_id))
        except ValueError:
            return None


def _parse_header(raw: bytes) -> SerHeader:
    if len(raw) < HEADER_SIZE:
        raise ValueError("file is too small to be a SER file")
    (fid, lu_id, color_id, little, width, height, depth, count, observer, instrument,
     telescope, dt_local, dt_utc) = _HEADER_STRUCT.unpack(raw[:HEADER_SIZE])
    if fid != FILE_ID:
        raise ValueError("not a SER file (bad FileID)")
    if width <= 0 or height <= 0 or not 1 <= depth <= 16 or count < 0:
        raise ValueError("corrupt SER header")
    return SerHeader(
        file_id=fid.decode("ascii"), lu_id=lu_id, color_id=color_id, little_endian=bool(little),
        width=width, height=height, pixel_depth=depth, frame_count=count,
        observer=_decode(observer), instrument=_decode(instrument), telescope=_decode(telescope),
        datetime_local=dt_local, datetime_utc=dt_utc,
    )


def _roughness(a: np.ndarray) -> float:
    """Mean absolute horizontal neighbor difference over the center crop."""
    h, w = a.shape[:2]
    crop = a[h // 4: 3 * h // 4, w // 4: 3 * w // 4].astype(np.int32)
    return float(np.abs(np.diff(crop, axis=1)).mean())


def _detect_byte_order(path: Path, header: SerHeader, frame_index: int) -> str | None:
    """Pick the byte order whose reading of one frame is far smoother; None if unclear.

    Real images are smooth, so the wrong order (high and low bytes swapped) is much rougher.
    """
    shape = (header.height, header.width) + ((3,) if header.planes == 3 else ())
    count = header.width * header.height * header.planes
    raw = np.fromfile(path, dtype="<u2", count=count, offset=HEADER_SIZE + frame_index * header.frame_nbytes)
    if raw.size != count:
        return None
    raw = raw.reshape(shape)
    little, big = _roughness(raw), _roughness(raw.byteswap())
    if max(little, big) < 2 * min(little, big) or max(little, big) == 0:
        return None
    return "<" if little < big else ">"


class SerReader:
    """Random-access, memory-mapped SER reader. Frames are copied out on read.

    For 16-bit data the byte order is `byte_order` ('<' or '>') if given; otherwise it is
    detected from the pixel data, because capture programs often write the header flag
    wrongly. The header flag is only used when detection is inconclusive (e.g. a black frame).
    `byte_order_source` reports which of 'override', 'detected', 'flag' or 'n/a' (8-bit) was used.
    """

    def __init__(self, path: str | Path, byte_order: str | None = None):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            self.header = _parse_header(f.read(HEADER_SIZE))
        h = self.header
        available = (self.path.stat().st_size - HEADER_SIZE) // h.frame_nbytes
        self._count = min(h.frame_count, available)
        self.truncated = self._count < h.frame_count

        if h.bytes_per_sample == 1:
            self._dtype = np.dtype("u1")
            self.byte_order_source = "n/a"
        else:
            order = byte_order
            self.byte_order_source = "override"
            if order is None and self._count > 0:
                order = _detect_byte_order(self.path, h, self._count // 2)
                self.byte_order_source = "detected"
            if order is None:
                order = "<" if h.little_endian else ">"
                self.byte_order_source = "flag"
            self._dtype = np.dtype(order + "u2")

        shape = (self._count, h.height, h.width) + ((3,) if h.planes == 3 else ())
        self._mm = (
            np.memmap(self.path, mode="r", dtype=self._dtype, offset=HEADER_SIZE, shape=shape)
            if self._count > 0 else None
        )

    def __len__(self) -> int:
        return self._count

    def __enter__(self) -> SerReader:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._mm = None

    @property
    def frame_shape(self) -> tuple[int, ...]:
        h = self.header
        return (3, h.height, h.width) if h.planes == 3 else (h.height, h.width)

    def read_frame(self, index: int) -> np.ndarray:
        if not -self._count <= index < self._count:
            raise IndexError(f"frame {index} out of range (0..{self._count - 1})")
        frame = self._mm[index]
        if self.header.planes == 3:
            frame = frame.transpose(2, 0, 1)
            if self.header.color_id == SerColor.BGR:
                frame = frame[::-1]
        return np.array(frame, dtype=np.dtype(f"={self._dtype.kind}{self._dtype.itemsize}"), order="C")

    def read_rows(self, index: int, y0: int, y1: int) -> np.ndarray:
        """Rows y0..y1 of one frame as (rows, W) or, for colour, (3, rows, W) in RGB order (only those rows are touched)."""
        if not -self._count <= index < self._count:
            raise IndexError(f"frame {index} out of range (0..{self._count - 1})")
        part = self._mm[index, y0:y1]
        if self.header.planes == 3:
            part = part.transpose(2, 0, 1)
            if self.header.color_id == SerColor.BGR:
                part = part[::-1]
        return np.array(part, dtype=np.dtype(f"={self._dtype.kind}{self._dtype.itemsize}"), order="C")

    def iter_frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> Iterator[np.ndarray]:
        for i in range(*slice(start, stop, step).indices(self._count)):
            yield self.read_frame(i)

    def timestamps_ticks(self) -> np.ndarray | None:
        """UTC timestamps (100 ns ticks since 0001-01-01), or None if the file has no trailer."""
        if not hasattr(self, "_ticks"):
            h = self.header
            trailer = HEADER_SIZE + h.frame_count * h.frame_nbytes
            if h.frame_count == 0 or self.path.stat().st_size < trailer + h.frame_count * 8:
                self._ticks = None
            else:
                self._ticks = np.fromfile(self.path, dtype="<i8", count=h.frame_count, offset=trailer)
        return self._ticks

    def timestamps(self) -> list[datetime] | None:
        ticks = self.timestamps_ticks()
        return None if ticks is None else [ticks_to_datetime(int(t)) for t in ticks]


def write_ser(
    path: str | Path,
    frames: Iterable[np.ndarray],
    *,
    color_id: int = SerColor.MONO,
    pixel_depth: int | None = None,
    little_endian: bool = True,
    observer: str = "",
    instrument: str = "",
    telescope: str = "",
    utc_ticks: Iterable[int] | None = None,
) -> int:
    """Stream frames to a SER file; returns the number of frames written.

    Frames are (H, W) or, for RGB/BGR, (C, H, W) in RGB order. uint8 and uint16 only.
    """
    color_id = int(color_id)
    is_color = color_id in (SerColor.RGB, SerColor.BGR)
    count = 0
    width = height = 0
    dtype = None
    ticks = None if utc_ticks is None else list(utc_ticks)

    def header_bytes(n: int) -> bytes:
        enc = _encode
        return _HEADER_STRUCT.pack(
            FILE_ID, 0, color_id, int(little_endian), width, height, pixel_depth or 8, n,
            enc(observer), enc(instrument), enc(telescope), ticks[0] if ticks else 0,
            ticks[0] if ticks else 0,
        )

    with open(path, "wb") as f:
        f.write(b"\0" * HEADER_SIZE)
        for frame in frames:
            frame = np.asarray(frame)
            if count == 0:
                if frame.dtype not in (np.uint8, np.uint16):
                    raise TypeError("SER frames must be uint8 or uint16")
                pixel_depth = pixel_depth or (8 if frame.dtype == np.uint8 else 16)
                height, width = frame.shape[-2:]
                dtype = np.dtype("u1") if pixel_depth <= 8 else np.dtype(("<" if little_endian else ">") + "u2")
            if is_color:
                frame = frame.transpose(1, 2, 0)
                if color_id == SerColor.BGR:
                    frame = frame[..., ::-1]
            f.write(np.ascontiguousarray(frame, dtype=dtype).tobytes())
            count += 1
        if ticks is not None:
            if len(ticks) != count:
                raise ValueError("utc_ticks must have one entry per frame")
            f.write(np.asarray(ticks, dtype="<i8").tobytes())
        f.seek(0)
        f.write(header_bytes(count))
    return count
