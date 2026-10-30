import struct
from datetime import datetime

import numpy as np
import pytest

from astrokit.io import SerColor, SerReader, write_ser
from astrokit.io.ser_io import HEADER_SIZE, datetime_to_ticks, ticks_to_datetime

RNG = np.random.default_rng(0)


def rand(shape, dtype):
    return RNG.integers(0, np.iinfo(dtype).max, size=shape, dtype=dtype, endpoint=True)


def test_mono8_roundtrip(tmp_path):
    frames = [rand((6, 8), np.uint8) for _ in range(5)]
    path = tmp_path / "a.ser"
    assert write_ser(path, frames, observer="me", instrument="cam", telescope="scope") == 5
    with SerReader(path) as ser:
        assert len(ser) == 5
        assert (ser.header.width, ser.header.height, ser.header.pixel_depth) == (8, 6, 8)
        assert (ser.header.observer, ser.header.instrument, ser.header.telescope) == ("me", "cam", "scope")
        for i, f in enumerate(frames):
            np.testing.assert_array_equal(ser.read_frame(i), f)
        np.testing.assert_array_equal(ser.read_frame(-1), frames[-1])
        with pytest.raises(IndexError):
            ser.read_frame(5)


@pytest.mark.parametrize("little_endian", [True, False])
def test_mono16_endianness(tmp_path, little_endian):
    frames = [rand((6, 8), np.uint16) for _ in range(3)]
    path = tmp_path / "b.ser"
    write_ser(path, frames, little_endian=little_endian)
    with SerReader(path) as ser:
        out = ser.read_frame(1)
        assert out.dtype == np.uint16 and out.dtype.isnative
        np.testing.assert_array_equal(out, frames[1])


def test_byte_order_override(tmp_path):
    frame = rand((4, 4), np.uint16)
    path = tmp_path / "c.ser"
    write_ser(path, [frame], little_endian=True)
    with SerReader(path, byte_order=">") as ser:
        np.testing.assert_array_equal(ser.read_frame(0), frame.byteswap())


@pytest.mark.parametrize("color", [SerColor.RGB, SerColor.BGR])
def test_color_roundtrip_is_rgb_channels_first(tmp_path, color):
    frames = [rand((3, 6, 8), np.uint8) for _ in range(2)]
    path = tmp_path / "d.ser"
    write_ser(path, frames, color_id=color)
    with SerReader(path) as ser:
        assert ser.frame_shape == (3, 6, 8)
        np.testing.assert_array_equal(ser.read_frame(1), frames[1])


def test_bayer_header(tmp_path):
    path = tmp_path / "e.ser"
    write_ser(path, [rand((4, 6), np.uint16)], color_id=SerColor.BAYER_GRBG)
    with SerReader(path) as ser:
        assert ser.header.bayer_pattern == "GRBG"
        assert ser.read_frame(0).shape == (4, 6)


def test_timestamps(tmp_path):
    t0 = datetime(2026, 10, 30, 12, 0, 0, 500000)
    ticks = [datetime_to_ticks(t0) + i * 1_000_000 for i in range(3)]
    path = tmp_path / "f.ser"
    write_ser(path, [rand((4, 4), np.uint8) for _ in range(3)], utc_ticks=ticks)
    with SerReader(path) as ser:
        assert ser.timestamps()[0] == t0
        assert ser.timestamps_ticks().tolist() == ticks
    assert ticks_to_datetime(datetime_to_ticks(t0)) == t0


def test_no_trailer_means_no_timestamps(tmp_path):
    path = tmp_path / "g.ser"
    write_ser(path, [rand((4, 4), np.uint8)])
    with SerReader(path) as ser:
        assert ser.timestamps() is None


def test_truncated_file_uses_available_frames(tmp_path):
    path = tmp_path / "h.ser"
    write_ser(path, [rand((6, 8), np.uint8) for _ in range(5)])
    path.write_bytes(path.read_bytes()[: HEADER_SIZE + 3 * 48 + 10])
    with SerReader(path) as ser:
        assert len(ser) == 3 and ser.truncated
        assert len(list(ser.iter_frames())) == 3


def test_iter_frames_slice(tmp_path):
    frames = [rand((4, 4), np.uint8) for _ in range(6)]
    path = tmp_path / "i.ser"
    write_ser(path, frames)
    with SerReader(path) as ser:
        got = list(ser.iter_frames(1, 6, 2))
    assert len(got) == 3
    np.testing.assert_array_equal(got[1], frames[3])


def smooth16(shape=(64, 64)):
    gradient = np.linspace(2000, 40000, shape[0] * shape[1]).reshape(shape)
    return (gradient + RNG.normal(0, 20, shape)).astype(np.uint16)


def set_endian_flag(path, little):
    with open(path, "r+b") as f:
        f.seek(22)
        f.write(struct.pack("<i", int(little)))


@pytest.mark.parametrize("data_little", [True, False])
@pytest.mark.parametrize("flag_little", [True, False])
def test_16bit_byte_order_detected_regardless_of_flag(tmp_path, data_little, flag_little):
    frames = [smooth16() for _ in range(3)]
    path = tmp_path / "k.ser"
    write_ser(path, frames, little_endian=data_little)
    set_endian_flag(path, flag_little)
    with SerReader(path) as ser:
        assert ser.byte_order_source == "detected"
        for i, f in enumerate(frames):
            np.testing.assert_array_equal(ser.read_frame(i), f)


def test_override_beats_detection(tmp_path):
    frame = smooth16()
    path = tmp_path / "l.ser"
    write_ser(path, [frame], little_endian=True)
    with SerReader(path, byte_order=">") as ser:
        assert ser.byte_order_source == "override"
        np.testing.assert_array_equal(ser.read_frame(0), frame.byteswap())


def test_inconclusive_detection_falls_back_to_flag(tmp_path):
    path = tmp_path / "m.ser"
    write_ser(path, [np.zeros((16, 16), np.uint16)], little_endian=False)
    with SerReader(path) as ser:
        assert ser.byte_order_source == "flag"
        assert ser.read_frame(0).max() == 0


def test_8bit_has_no_byte_order(tmp_path):
    path = tmp_path / "n.ser"
    write_ser(path, [rand((4, 4), np.uint8)])
    with SerReader(path) as ser:
        assert ser.byte_order_source == "n/a"


def test_rejects_non_ser(tmp_path):
    path = tmp_path / "j.ser"
    path.write_bytes(b"x" * 300)
    with pytest.raises(ValueError):
        SerReader(path)
