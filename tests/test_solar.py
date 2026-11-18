"""Solar stacking: finding the disc, aligning by the disc or by the surface, the result's size, SER input."""

import cv2
import numpy as np
import pytest

from astrokit.io import SerColor, read_fits, write_ser
from astrokit.pipeline import Cancelled, task_solar
from astrokit.solar import (
    SolarError,
    SolarSettings,
    _Correlator,
    find_disc,
    fixed_pattern,
    stack_solar,
)

H, W = 300, 400


def sun(cx, cy, radius=110.0, seed=1, size=(H, W), texture=8.0):
    """A solar disc with limb darkening, a soft edge and some surface texture; `radius` far beyond the frame: a close-up."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rho = np.hypot(xx - cx, yy - cy) / radius
    disc = np.clip(1 - rho ** 2, 0, None) ** 0.35
    edge = 1 / (1 + np.exp(np.clip((rho - 1) * radius / 1.2, -50, 50)))
    rough = np.random.default_rng(seed).normal(0, 1, (h // 4 + 2, w // 4 + 2)).astype(np.float32)
    rough = cv2.resize(cv2.GaussianBlur(rough, (0, 0), 1.0), (w + 8, h + 8), interpolation=cv2.INTER_CUBIC)[:h, :w] * texture
    return (200 * disc * edge + 3 + rough * edge).astype(np.float32)


def moved(image, dx, dy):
    """The picture with its content moved by (dx, dy) pixels."""
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (image.shape[1], image.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def noisy(image, sigma, rng):
    return image + rng.normal(0, sigma, image.shape).astype(np.float32)


def edge_steepness(image):
    """The steepest brightness change of the (slightly smoothed) picture: a limb smeared by jitter is flatter."""
    blur = cv2.GaussianBlur(np.nan_to_num(image), (0, 0), 1.5)
    gradient = np.hypot(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))
    return float(gradient[40:-40, 60:-60].max())  # away from the frame's border


def video(tmp_path, frames, name="sun.ser"):
    path = tmp_path / name
    write_ser(path, [np.clip(f, 0, 65535).astype(np.uint16) for f in frames], pixel_depth=16)
    return path


def jittered(base, rng, n=14, spread=5.0, sigma=3.0):
    """Frames whose content moved by known sub-pixel amounts; returns frames and the movements."""
    moves = rng.uniform(-spread, spread, (n, 2))
    return [noisy(moved(base, dx, dy), sigma, rng) for dx, dy in moves], moves


# -- the disc ---------------------------------------------------------------------------------------------------


def test_the_disc_is_found_to_a_fraction_of_a_pixel():
    rng = np.random.default_rng(0)
    for _ in range(6):
        cx, cy = 200 + rng.uniform(-20, 20), 150 + rng.uniform(-15, 15)
        disc = find_disc(noisy(sun(cx, cy), 4.0, rng))
        assert disc.complete and abs(disc.x - cx) < 0.3 and abs(disc.y - cy) < 0.3
        assert 100 < disc.radius < 112 and disc.spread < 0.6


def test_a_cut_disc_a_close_up_and_an_empty_frame_are_not_complete_discs():
    rng = np.random.default_rng(1)
    assert not find_disc(noisy(sun(30, 150), 3.0, rng)).complete  # the disc is cut by the left edge
    assert not find_disc(noisy(sun(200, 150, radius=900), 3.0, rng)).complete  # a close-up: no sky at all
    assert find_disc(np.full((H, W), 5.0, np.float32)) is None
    assert find_disc(np.full((H, W), np.nan, np.float32)) is None


def test_clouds_over_half_the_disc_are_not_mistaken_for_a_complete_disc():
    frame = sun(200, 150)
    frame[:, 200:] *= 0.05
    assert not find_disc(frame).complete or find_disc(frame).radius < 80  # either rejected or clearly a different size


# -- full disc ------------------------------------------------------------------------------------------------------


def test_full_disc_frames_are_aligned_by_the_disc_centre(tmp_path):
    rng = np.random.default_rng(2)
    base = sun(200, 150)
    frames, moves = jittered(base, rng)
    result = stack_solar([video(tmp_path, frames)], SolarSettings(mode="disc"))
    assert result.mode == "disc" and len(result.used) == 14 and not result.failed and len(result.discs) == 14
    offsets = np.array(result.shifts)
    error = offsets + moves  # a frame whose content moved by +m needs an offset of -m
    error -= np.median(error, axis=0)
    assert np.abs(error).max() < 0.35
    assert edge_steepness(result.data) > 1.25 * edge_steepness(np.mean(frames, axis=0))  # the limb is sharper than in a plain average
    assert result.data.shape == (H, W) and result.data.dtype == np.float32 and result.header["NCOMBINE"] == 14


def test_auto_mode_chooses_the_disc_for_a_whole_sun_and_the_surface_for_a_close_up(tmp_path):
    rng = np.random.default_rng(3)
    whole, _ = jittered(sun(200, 150), rng, n=6)
    closeup, _ = jittered(sun(200, 150, radius=900), rng, n=6)
    assert stack_solar([video(tmp_path, whole, "a.ser")]).mode == "disc"
    assert stack_solar([video(tmp_path, closeup, "b.ser")]).mode == "surface"


def test_frames_without_a_whole_disc_are_left_out_and_named(tmp_path):
    rng = np.random.default_rng(4)
    frames, _ = jittered(sun(200, 150), rng, n=8)
    frames[2] = noisy(sun(25, 150), 3.0, rng)  # the Sun slipped out of the frame
    frames[5] = np.full((H, W), 4.0, np.float32) + rng.normal(0, 1, (H, W)).astype(np.float32)  # cloud: nothing
    path = video(tmp_path, frames)
    result = stack_solar([path], SolarSettings(mode="disc"))
    assert len(result.used) == 6 and sorted(p.name for p, _ in result.failed) == ["sun.ser|2", "sun.ser|5"]
    assert result.header["NCOMBINE"] == 6


def test_a_video_without_any_whole_disc_asks_for_the_other_mode(tmp_path):
    rng = np.random.default_rng(5)
    frames, _ = jittered(sun(200, 150, radius=900), rng, n=4)
    with pytest.raises(SolarError, match="부분"):
        stack_solar([video(tmp_path, frames)], SolarSettings(mode="disc"))


# -- partial disc and close-ups ----------------------------------------------------------------------------------------


def test_a_close_up_is_aligned_by_what_it_shows(tmp_path):
    rng = np.random.default_rng(6)
    base = sun(200, 150, radius=900, seed=7, texture=14.0)
    frames, moves = jittered(base, rng, n=14, spread=15.0, sigma=2.0)
    result = stack_solar([video(tmp_path, frames)], SolarSettings(mode="surface"))
    assert result.mode == "surface" and len(result.used) == 14
    error = np.array(result.shifts) + moves
    error -= np.median(error, axis=0)
    assert np.abs(error).max() < 0.5


def test_a_part_of_the_disc_with_the_limb_in_view_is_aligned_too(tmp_path):
    rng = np.random.default_rng(7)
    base = sun(330, 150, radius=190)  # the disc runs out of the frame on the right and top/bottom
    frames, moves = jittered(base, rng, n=12, spread=12.0)
    result = stack_solar([video(tmp_path, frames)], SolarSettings(mode="surface"))
    assert len(result.used) == 12
    error = np.array(result.shifts) + moves
    error -= np.median(error, axis=0)
    assert np.abs(error).max() < 0.5


def test_a_picture_that_drifts_through_the_whole_frame_is_followed_by_keyframes(tmp_path):
    rng = np.random.default_rng(8)
    base = sun(500, 400, radius=900, seed=9, texture=14.0, size=(800, 1000))
    n = 36
    moves = np.column_stack([np.linspace(0, -150, n), np.linspace(0, -70, n)]) + rng.uniform(-1, 1, (n, 2))
    frames = [noisy(moved(base, dx, dy), 2.0, rng)[200:500, 300:700] for dx, dy in moves]
    result = stack_solar([video(tmp_path, frames)], SolarSettings(mode="surface", canvas="all"))
    assert len(result.used) == n and result.keyframes >= 2
    error = np.array(result.shifts) + moves
    error -= np.median(error, axis=0)
    assert np.abs(error).max() < 1.0
    assert result.data.shape[1] > W + 100 and result.data.shape[0] > H + 40  # the whole swept area


def test_a_fixed_pattern_does_not_hold_the_match_at_zero(tmp_path):
    rng = np.random.default_rng(9)
    base = sun(200, 150, radius=900, seed=11, texture=10.0)
    dust = np.zeros((H, W), np.float32)
    for _ in range(12):  # dark dust shadows that never move
        cv2.circle(dust, (int(rng.integers(20, W - 20)), int(rng.integers(20, H - 20))), int(rng.integers(6, 14)), -40.0, -1)
    dust = cv2.GaussianBlur(dust, (0, 0), 2.0)
    rows = rng.normal(0, 2.0, (H, 1)).astype(np.float32)  # row noise, too
    moves = rng.uniform(-14, 14, (16, 2))
    frames = [noisy(moved(base, dx, dy) + dust + rows, 1.5, rng) for dx, dy in moves]
    path = video(tmp_path, [f + 80 for f in frames])
    result = stack_solar([path], SolarSettings(mode="surface"))
    error = np.array(result.shifts) + moves
    error -= np.median(error, axis=0)
    assert len(result.used) == 16 and np.abs(error).max() < 0.7


def test_the_fixed_pattern_is_only_taken_out_when_the_pictures_differ():
    rng = np.random.default_rng(10)
    corr = _Correlator((H, W))
    base = sun(200, 150, radius=900, seed=3, texture=10.0)
    still = [noisy(base, 1.0, rng) for _ in range(12)]
    assert fixed_pattern(corr, lambda i: still[i], 12) is None  # nothing moves: the median is the picture itself
    dust = np.zeros((H, W), np.float32)
    cv2.circle(dust, (100, 100), 10, -60.0, -1)
    shaking = [noisy(moved(base, *rng.uniform(-15, 15, 2)) + dust, 1.0, rng) for _ in range(12)]
    pattern = fixed_pattern(corr, lambda i: shaking[i], 12)
    assert pattern is not None and pattern.shape == corr.size
    assert fixed_pattern(corr, lambda i: still[i], 5) is None  # too few frames to tell


# -- the size of the result -------------------------------------------------------------------------------------------


def test_the_result_can_keep_the_frame_size_or_cover_what_all_frames_share_or_everything(tmp_path):
    rng = np.random.default_rng(11)
    frames, moves = jittered(sun(200, 150), rng, n=10, spread=12.0)
    path = video(tmp_path, frames)
    same = stack_solar([path], SolarSettings(mode="disc", canvas="frame"))
    common = stack_solar([path], SolarSettings(mode="disc", canvas="common"))
    everything = stack_solar([path], SolarSettings(mode="disc", canvas="all"))
    assert same.data.shape == (H, W)
    assert common.data.shape[0] < H and common.data.shape[1] < W and not np.isnan(common.data).any()
    assert everything.data.shape[0] > H and everything.data.shape[1] > W
    assert common.coverage.min() == 10 and everything.coverage.max() == 10 and everything.coverage.min() < 10
    assert np.isnan(everything.data[everything.coverage == 0]).all()


def test_frames_that_share_nothing_are_reported_for_the_common_area(tmp_path):
    from astrokit.solar import _canvas

    with pytest.raises(SolarError, match="겹치는"):
        _canvas([(0.0, 0.0), (500.0, 0.0)], (H, W), "common")


# -- inputs and outputs ------------------------------------------------------------------------------------------------


def test_the_frames_of_a_video_can_be_chosen(tmp_path):
    rng = np.random.default_rng(12)
    frames, _ = jittered(sun(200, 150), rng, n=20)
    path = video(tmp_path, frames)
    result = stack_solar([path], SolarSettings(mode="disc", first=4, last=16, every=3))
    assert [p.name for p in result.used] == ["sun.ser|4", "sun.ser|7", "sun.ser|10", "sun.ser|13"]
    with pytest.raises(SolarError, match="2장"):
        stack_solar([path], SolarSettings(first=19))


def test_fits_frames_and_several_videos_work_like_one_video(tmp_path):
    from astrokit.io import write_fits

    rng = np.random.default_rng(13)
    frames, _ = jittered(sun(200, 150), rng, n=6)
    fits_paths = []
    for i, frame in enumerate(frames[:2]):
        write_fits(tmp_path / f"f{i}.fits", frame.astype(np.float32))
        fits_paths.append(tmp_path / f"f{i}.fits")
    result = stack_solar([video(tmp_path, frames[2:4], "one.ser"), *fits_paths, video(tmp_path, frames[4:], "two.ser")],
                         SolarSettings(mode="disc"))
    assert len(result.used) == 6 and result.mode == "disc"


def test_colour_videos_give_a_colour_stack(tmp_path):
    rng = np.random.default_rng(14)
    base = sun(200, 150)
    frames = []
    for _ in range(6):
        dx, dy = rng.uniform(-4, 4, 2)
        gray = moved(base, dx, dy)
        frames.append(np.clip(np.stack([gray, 0.8 * gray, 0.5 * gray]) + rng.normal(0, 2, (3, H, W)), 0, 255).astype(np.uint8))
    path = tmp_path / "rgb.ser"
    write_ser(path, frames, color_id=SerColor.RGB)
    result = stack_solar([path], SolarSettings(mode="disc"))
    assert result.data.shape == (3, H, W)
    assert np.nanmax(result.data[1]) == pytest.approx(0.8 * np.nanmax(result.data[0]), rel=0.03)


def test_progress_is_reported_and_an_exception_from_it_stops_the_work(tmp_path):
    rng = np.random.default_rng(15)
    frames, _ = jittered(sun(200, 150), rng, n=8)
    path = video(tmp_path, frames)
    seen = []
    stack_solar([path], SolarSettings(mode="disc"), progress=lambda stage, done, total: seen.append((stage, done, total)))
    assert seen[0] == ("align", 0, 8) and ("align", 8, 8) in seen and seen[-1] == ("stack", 8, 8)

    class Stop(Exception):
        pass

    def stop(stage, done, total):
        if stage == "stack" and done >= 3:
            raise Stop

    with pytest.raises(Stop):
        stack_solar([path], SolarSettings(mode="disc"), progress=stop)


def test_the_task_writes_a_fits_file_and_describes_what_it_did(tmp_path):
    rng = np.random.default_rng(16)
    frames, _ = jittered(sun(200, 150), rng, n=8)
    frames[3] = np.full((H, W), 4.0, np.float32)
    path = video(tmp_path, frames)
    events = []
    output = tmp_path / "out" / "solar.fits"
    result = task_solar([path], SolarSettings(mode="auto"), output, progress=lambda *a: events.append(a))
    assert result.kind == "solar" and result.open_path == output and result.outputs == [output]
    saved = read_fits(output)
    assert saved.data.shape == (H, W) and saved.header["NCOMBINE"] == 7 and saved.header["ROWORDER"] == "TOP-DOWN"
    assert "7/8장" in result.lines[0] and "전체 원반" in result.lines[0] and "sun.ser|3" in "\n".join(result.lines)
    assert result.failed and {stage for stage, *_ in events} >= {"align", "stack", "save"}
    with pytest.raises(Cancelled):
        task_solar([path], SolarSettings(mode="disc"), tmp_path / "x.fits", should_cancel=lambda: True)
    assert not (tmp_path / "x.fits").exists()


def test_settings_are_checked(tmp_path):
    for bad in (SolarSettings(mode="x"), SolarSettings(canvas="x"), SolarSettings(interpolation="x")):
        with pytest.raises(ValueError):
            stack_solar([tmp_path / "none.ser"], bad)
