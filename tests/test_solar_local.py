"""Multi-point alignment of solar frames: measuring squares, the field made of them, choosing the sharpest frames."""

import cv2
import numpy as np
import pytest
from test_solar import H, W, moved, sun, video

from astrokit.pipeline import Cancelled, task_solar
from astrokit.solar import SolarSettings, _Correlator, noise_level, stack_solar
from astrokit.solar_local import LocalAligner, _fill, select_best


def spotted_surface():
    base = sun(200, 150, radius=900, seed=5, texture=14.0)
    for cx, cy, r, depth in ((120, 100, 5, 70), (260, 190, 4, 60), (300, 80, 3, 50), (80, 220, 6, 70)):
        cv2.circle(base, (cx, cy), r, 100 - depth, -1)
    return cv2.GaussianBlur(base, (0, 0), 1.0)


def distorted_frames(base, rng, n, amplitude=3.0, blur=(0.0, 1.8), jitter=6.0, noise=3.0):
    """Frames seen through 'turbulence': a smooth random warp, a random blur, a global jitter and noise."""
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    frames = []
    for _ in range(n):
        fx = cv2.resize(rng.normal(0, 1, (5, 6)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amplitude
        fy = cv2.resize(rng.normal(0, 1, (5, 6)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amplitude
        frame = cv2.remap(base, xx - fx, yy - fy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        sigma = rng.uniform(*blur)
        if sigma > 0.3:
            frame = cv2.GaussianBlur(frame, (0, 0), sigma)
        frames.append(moved(frame, *rng.uniform(-jitter, jitter, 2)) + rng.normal(0, noise, (H, W)).astype(np.float32))
    return frames


def detail_error(stack, base):
    """How far the stack's fine structure is from the truth, in units of the truth's (no rescaling: a blurred stack scores badly)."""
    crop = (slice(40, H - 40), slice(40, W - 40))
    stack = np.nan_to_num(stack)
    fine = stack - cv2.GaussianBlur(stack, (0, 0), 4)
    truth = (base - cv2.GaussianBlur(base, (0, 0), 4))[crop]
    best = np.inf
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            part = np.roll(np.roll(fine, dy, 0), dx, 1)[crop]
            best = min(best, float(np.sqrt(((part - truth) ** 2).sum() / (truth ** 2).sum())))
    return best


def similarity(stack, base, detail=False):
    """Best normalized correlation with the true picture over small shifts (the stack sits at the median position).

    detail=True compares only the fine structure (the picture minus its smooth version): how sharp the stack is.
    """
    crop = (slice(40, H - 40), slice(40, W - 40))
    stack = np.nan_to_num(stack)
    if detail:
        stack, base = stack - cv2.GaussianBlur(stack, (0, 0), 4), base - cv2.GaussianBlur(base, (0, 0), 4)
    truth = base[crop] - base[crop].mean()
    best = -1.0
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            part = np.roll(np.roll(stack, dy, 0), dx, 1)[crop]
            part = part - part.mean()
            best = max(best, float((part * truth).sum() / np.sqrt((part * part).sum() * (truth * truth).sum())))
    return best


# -- the squares ------------------------------------------------------------------------------------------------


def test_squares_measure_a_different_shift_in_different_places():
    base = spotted_surface()
    rng = np.random.default_rng(1)
    left = moved(base, 3.0, -2.0)
    right = moved(base, -2.0, 1.0)
    frame = np.hstack([left[:, : W // 2], right[:, W // 2:]]) + rng.normal(0, 1, (H, W)).astype(np.float32)
    reference = base + rng.normal(0, 1, (H, W)).astype(np.float32)
    correlator = _Correlator((H, W))
    aligner = LocalAligner(correlator, (H, W), 64, 12, noise_level(reference) * correlator.noise_gain())
    aligner.set_reference(reference)
    measured = aligner.measure(frame)
    trusted = aligner.reliable(measured)
    shifts = measured.shifts.reshape(aligner.ny, aligner.nx, 2)
    columns = (np.arange(aligner.nx) + 0.5) * aligner.step
    left_cells = trusted & (columns < W / 2 - 40)[None, :]
    right_cells = trusted & (columns > W / 2 + 40)[None, :]
    assert left_cells.sum() >= 5 and right_cells.sum() >= 5
    # content that was moved by (+3, -2) needs (-3, +2) to get back
    assert np.abs(np.median(shifts[left_cells], axis=0) - [-3.0, 2.0]).max() < 0.5
    assert np.abs(np.median(shifts[right_cells], axis=0) - [2.0, -1.0]).max() < 0.5


def test_squares_without_detail_are_not_trusted_and_are_filled_from_their_neighbours():
    rng = np.random.default_rng(2)
    flat = np.full((H, W), 100.0, np.float32) + rng.normal(0, 1, (H, W)).astype(np.float32)
    correlator = _Correlator((H, W))
    aligner = LocalAligner(correlator, (H, W), 64, 12, noise_level(flat) * correlator.noise_gain())
    aligner.set_reference(flat)
    assert not aligner.reference_ok.any()  # nothing to hold on to
    values = np.zeros((aligner.ny, aligner.nx, 2), np.float32)
    values[3, 4] = (5.0, -2.0)
    valid = np.zeros((aligner.ny, aligner.nx), bool)
    valid[3, 4] = True
    filled = _fill(values, valid)
    assert np.allclose(filled, [5.0, -2.0])  # one known square gives its value to all the others
    dense = aligner.dense(values, valid)
    assert dense.shape == (H, W, 2) and np.allclose(dense, [5.0, -2.0], atol=1e-3)
    assert np.allclose(aligner.dense(np.zeros((aligner.ny, aligner.nx, 2)), np.zeros((aligner.ny, aligner.nx), bool)), 0)


def test_the_field_is_smooth_and_follows_the_measured_shifts():
    correlator = _Correlator((H, W))
    aligner = LocalAligner(correlator, (H, W), 64, 12, 0.0)
    ramp = np.zeros((aligner.ny, aligner.nx, 2), np.float32)
    ramp[..., 0] = np.linspace(-4, 4, aligner.nx)[None, :]
    dense = aligner.dense(ramp, np.ones((aligner.ny, aligner.nx), bool))
    assert dense[100, 20, 0] < dense[100, 200, 0] < dense[100, 380, 0] and abs(dense[:, :, 1]).max() < 1e-3
    assert np.abs(np.diff(dense[100, :, 0])).max() < 0.2  # no steps between squares


def test_the_sharpest_frames_are_chosen_square_by_square():
    quality = np.array([[1.0, 9.0], [5.0, 8.0], [3.0, 1.0], [9.0, 2.0]])
    usable = np.ones_like(quality, bool)
    chosen = select_best(quality, usable, 50)
    assert chosen.tolist() == [[False, True], [True, True], [False, False], [True, False]]
    assert select_best(quality, usable, 100).all()
    assert select_best(quality, usable, 1).sum(axis=0).tolist() == [1, 1]
    usable[:, 0] = False  # a square where no shift can be trusted: nobody is rejected there
    assert select_best(quality, usable, 25)[:, 0].all()


# -- the whole stack --------------------------------------------------------------------------------------------


def test_multi_point_alignment_gives_a_picture_closer_to_the_truth_than_one_shift_per_frame(tmp_path):
    base = spotted_surface()
    rng = np.random.default_rng(3)
    path = video(tmp_path, distorted_frames(base, rng, 24))
    plain = stack_solar([path], SolarSettings(mode="surface"))
    local = stack_solar([path], SolarSettings(mode="surface", local=True, keep=100))
    assert plain.local is None and local.local["squares"] > 50 and 0 < local.local["trusted"] <= 1
    assert local.local["max_shift"] > 1.0 and local.local["rounds"] == 1
    assert similarity(local.data, base) > similarity(plain.data, base) + 0.02
    assert local.data.shape == plain.data.shape or local.data.shape[1] < plain.data.shape[1]  # the search range is cut off the border
    assert "multi-point" in " ".join(str(card) for card in local.header["HISTORY"])
    assert local.header["NCOMBINE"] == 24 and not local.failed


def test_choosing_the_sharpest_frames_helps_when_some_frames_are_much_blurrier(tmp_path):
    base = spotted_surface()
    rng = np.random.default_rng(4)
    sharp = distorted_frames(base, rng, 14, blur=(0.0, 0.3), noise=0.5)
    soft = distorted_frames(base, rng, 14, blur=(3.0, 4.0), noise=0.5)
    order = rng.permutation(28)
    frames = [(sharp + soft)[k] for k in order]
    path = video(tmp_path, frames)
    everything = stack_solar([path], SolarSettings(mode="surface", local=True, keep=100))
    best = stack_solar([path], SolarSettings(mode="surface", local=True, keep=50))
    assert detail_error(best.data, base) < detail_error(everything.data, base) - 0.015


def test_a_second_round_uses_the_stack_as_the_new_reference(tmp_path):
    base = spotted_surface()
    rng = np.random.default_rng(5)
    path = video(tmp_path, distorted_frames(base, rng, 16))
    result = stack_solar([path], SolarSettings(mode="surface", local=True, iterations=2))
    assert result.local["rounds"] == 2 and similarity(result.data, base) > 0.9


def test_local_alignment_also_works_on_a_whole_disc(tmp_path):
    rng = np.random.default_rng(6)
    frames = [moved(sun(200, 150), *rng.uniform(-4, 4, 2)) + rng.normal(0, 3, (H, W)).astype(np.float32) for _ in range(8)]
    result = stack_solar([video(tmp_path, frames)], SolarSettings(mode="disc", local=True, ap_size=48))
    assert result.mode == "disc" and result.local["size"] == 48 and len(result.used) == 8


def test_progress_has_a_local_stage_that_counts_to_the_end_and_can_stop_the_work(tmp_path):
    base = spotted_surface()
    rng = np.random.default_rng(7)
    path = video(tmp_path, distorted_frames(base, rng, 8))
    seen = []
    stack_solar([path], SolarSettings(mode="surface", local=True), progress=lambda s, d, t: seen.append((s, d, t)))
    local = [(d, t) for s, d, t in seen if s == "local"]
    assert local[0][0] == 0 and local[-1][0] == local[-1][1] and all(t == local[0][1] for _, t in local)
    assert not any(s == "stack" for s, _, _ in seen)  # the final stack is counted in the local stage

    class Stop(Exception):
        pass

    def stop(stage, done, total):
        if stage == "local" and done >= 12:
            raise Stop

    with pytest.raises(Stop):
        stack_solar([path], SolarSettings(mode="surface", local=True), progress=stop)


def test_the_local_settings_are_checked():
    for bad in (SolarSettings(ap_size=8), SolarSettings(search=0), SolarSettings(keep=0), SolarSettings(keep=101), SolarSettings(iterations=0)):
        with pytest.raises(ValueError):
            stack_solar(["x.ser"], bad)


def test_the_task_describes_the_multi_point_alignment(tmp_path):
    base = spotted_surface()
    rng = np.random.default_rng(8)
    path = video(tmp_path, distorted_frames(base, rng, 10))
    result = task_solar([path], SolarSettings(mode="surface", local=True, keep=60), tmp_path / "s.fits")
    text = "\n".join(result.lines)
    assert "다중 지점 정렬" in text and "60%" in text
    with pytest.raises(Cancelled):
        task_solar([path], SolarSettings(mode="surface", local=True), tmp_path / "t.fits", should_cancel=lambda: True)
