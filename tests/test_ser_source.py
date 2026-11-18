"""A SER video works wherever FITS frames do: reading, calibration, registration and stacking, with frame references."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from test_stacking import make_frames

from astrokit.calibration import calibrate_files, combine_frames
from astrokit.io import (
    SerColor,
    count_frames,
    expand_frames,
    frame_count,
    frame_name,
    frame_ref,
    is_ser,
    read_fits,
    read_header,
    split_ref,
    write_ser,
)
from astrokit.io.ser_io import datetime_to_ticks
from astrokit.io.sources import close_readers
from astrokit.pipeline import task_calibrate, task_master, task_register, task_stack
from astrokit.stacking import register_files, stack_lights


def ser_from_fits(paths, target: Path, **kwargs) -> Path:
    write_ser(target, [read_fits(p).data for p in paths], pixel_depth=16, **kwargs)
    return target


@pytest.fixture(autouse=True)
def _release():
    yield
    close_readers()


# -- references -------------------------------------------------------------------------------------------------


def test_a_frame_reference_is_a_path_that_names_one_frame(tmp_path):
    ref = frame_ref(tmp_path / "태양 영상.ser", 12)
    assert isinstance(ref, Path) and split_ref(ref) == (tmp_path / "태양 영상.ser", 12)
    assert split_ref(tmp_path / "a.ser") == (tmp_path / "a.ser", None)
    assert is_ser(ref) and is_ser(tmp_path / "A.SER") and not is_ser(tmp_path / "a.fits")
    assert split_ref(tmp_path / "x.fits|3") == (tmp_path / "x.fits|3", None)  # only SER files have frames
    assert split_ref(tmp_path / "a.ser|x") == (tmp_path / "a.ser|x", None)
    assert frame_name(ref) == "태양 영상_f000012" and frame_name(tmp_path / "a.fits") == "a" and frame_name(tmp_path / "v.ser") == "v"


def test_expand_turns_a_video_into_its_frames_and_leaves_fits_alone(tmp_path):
    video = tmp_path / "v.ser"
    write_ser(video, [np.full((4, 6), i, np.uint8) for i in range(10)])
    fits_path = tmp_path / "x.fits"
    assert frame_count(video) == 10 and count_frames([video, fits_path, frame_ref(video, 3)]) == 12
    assert expand_frames([fits_path]) == [fits_path]
    assert expand_frames([video, fits_path]) == [frame_ref(video, i) for i in range(10)] + [fits_path]
    assert expand_frames([video], start=2, stop=8, step=3) == [frame_ref(video, 2), frame_ref(video, 5)]
    assert expand_frames([frame_ref(video, 4)]) == [frame_ref(video, 4)]  # a reference is already a frame
    with pytest.raises(ValueError):
        expand_frames([video], step=0)


def test_a_frame_reads_like_a_fits_image_with_a_made_up_header(tmp_path):
    video = tmp_path / "v.ser"
    frames = [np.full((4, 6), 100 * (i + 1), np.uint16) for i in range(5)]
    start = datetime(2026, 7, 8, 12, 36, 14)
    ticks = [datetime_to_ticks(start) + i * 10_000_000 for i in range(5)]
    write_ser(video, frames, pixel_depth=16, instrument="ZWO ASI174MM", observer="나 me", utc_ticks=ticks)
    one = read_fits(frame_ref(video, 3))
    assert one.data.dtype == np.uint16 and (one.data == 400).all()
    assert one.header["INSTRUME"] == "ZWO ASI174MM" and one.header["OBSERVER"] == "? me"
    assert one.header["ROWORDER"] == "TOP-DOWN" and one.header["SERFRAME"] == 4 and one.header["SERFRAMS"] == 5
    assert one.header["DATE-OBS"].startswith("2026-07-08T12:36:17")
    assert (read_fits(video).data == 300).all()  # a bare file is its middle frame
    assert read_header(frame_ref(video, 0))["DATE-OBS"].startswith("2026-07-08T12:36:14")
    with pytest.raises(IndexError):
        read_fits(frame_ref(video, 9))


def test_bayer_and_colour_videos_describe_themselves(tmp_path):
    bayer = tmp_path / "b.ser"
    write_ser(bayer, [np.zeros((4, 6), np.uint8)], color_id=SerColor.BAYER_GRBG)
    assert read_header(bayer)["BAYERPAT"] == "GRBG"
    colour = tmp_path / "c.ser"
    frames = [np.arange(3 * 4 * 6, dtype=np.uint8).reshape(3, 4, 6)]
    write_ser(colour, frames, color_id=SerColor.RGB)
    image = read_fits(colour)
    assert image.data.shape == (3, 4, 6) and (image.data == frames[0]).all() and "BAYERPAT" not in image.header


# -- the same results as with FITS frames ---------------------------------------------------------------------------


def test_stacking_a_video_gives_the_same_image_as_stacking_its_frames_as_fits(tmp_path):
    paths, *_ = make_frames(tmp_path, 8)
    video = ser_from_fits(paths, tmp_path / "lights.ser")
    from_fits = stack_lights(paths, reference=4)
    from_ser = stack_lights([video], reference=4)
    assert len(from_ser.used) == 8 and from_ser.used[0] == frame_ref(video, 0)
    np.testing.assert_array_equal(from_ser.data, from_fits.data)
    assert from_ser.header["NCOMBINE"] == 8


def test_a_master_dark_can_be_made_from_a_video(tmp_path):
    rng = np.random.default_rng(1)
    frames = [rng.integers(90, 110, (20, 30)).astype(np.uint16) for _ in range(6)]
    video = tmp_path / "dark.ser"
    write_ser(video, frames, pixel_depth=16)
    master = combine_frames([video], method="mean")
    np.testing.assert_allclose(master.data, np.mean(frames, axis=0), rtol=1e-6)
    assert len(master.used) == 6 and master.header["NCOMBINE"] == 6


def test_calibrated_and_registered_frames_of_a_video_get_distinct_names(tmp_path):
    paths, *_ = make_frames(tmp_path, 4)
    video = ser_from_fits(paths, tmp_path / "v.ser")
    dark = np.full((500, 800), 10.0, np.float32)
    calibrated = calibrate_files([video], tmp_path / "cal", dark=dark)
    assert [p.name for p in calibrated] == [f"cal_v_f00000{i}.fits" for i in range(4)]
    np.testing.assert_allclose(read_fits(calibrated[1]).data, read_fits(paths[1]).data.astype(np.float32) - 10.0)
    registered = register_files([video], tmp_path / "reg", reference=1)
    assert [p.name for p in registered.outputs] == [f"r_v_f00000{i}.fits" for i in range(4)]


def test_the_step_tasks_accept_a_video_as_a_whole(tmp_path):
    from astrokit.pipeline import PipelineSettings

    paths, *_ = make_frames(tmp_path, 5)
    video = ser_from_fits(paths, tmp_path / "v.ser")
    settings = PipelineSettings(workers=2)
    master = task_master("dark", [video], settings, tmp_path / "m")
    assert "5/5장" in master.lines[0]
    cal = task_calibrate([video], {"dark": master.outputs[0]}, settings, tmp_path / "o")
    assert len(cal.outputs) == 5
    registered = task_register([video], settings, tmp_path / "o")  # one file, many frames: enough to register
    assert len(registered.outputs) == 5 and "5/5장" in registered.lines[0]
    stacked = task_stack(registered.outputs, settings, tmp_path / "o" / "stack.fits")
    assert "5/5장" in stacked.lines[0]


def test_a_truncated_video_uses_the_frames_it_has(tmp_path):
    paths, *_ = make_frames(tmp_path, 4)
    video = ser_from_fits(paths, tmp_path / "v.ser")
    data = video.read_bytes()
    video.write_bytes(data[: 178 + 3 * 500 * 800 * 2 + 1000])  # the last frame is cut in half
    close_readers()
    assert frame_count(video) == 3
