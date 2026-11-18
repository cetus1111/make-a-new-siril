import numpy as np
import pytest
from scipy.spatial import cKDTree
from synthetic import make_dataset
from test_stacking import SHAPE

import astrokit.stacking as stacking
from astrokit.calibration import combine_frames
from astrokit.io import read_fits, write_fits
from astrokit.pipeline import (
    TASKS,
    Cancelled,
    PipelineInputs,
    PipelineSettings,
    StepResult,
    planned_stages,
    run_pipeline,
    task_calibrate,
    task_master,
    task_register,
    task_stack,
)
from astrokit.registration import RegistrationError, detect_stars
from astrokit.stacking import _background_stats, register_files, stack_aligned, stack_lights


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("steps_raw"), n_lights=10)


@pytest.fixture(scope="module")
def calibrated(data, tmp_path_factory):
    """Lights calibrated with their masters: what registration is meant to be run on."""
    out = tmp_path_factory.mktemp("calibrated_steps")
    dark = task_master("dark", data["darks"], settings(), out).outputs[0]
    flat = task_master("flat", data["flats"], settings(), out).outputs[0]
    return task_calibrate(data["lights"], {"dark": dark, "flat": flat}, settings(), out).outputs


@pytest.fixture(scope="module")
def registered(calibrated, tmp_path_factory):
    out = tmp_path_factory.mktemp("registered")
    return register_files(calibrated, out, reference=4), out


def contrast_slope(a, b):
    """How much stronger a's structure is than b's (1.0 = same); 1.085 was the bug of normalizing warped frames."""
    both = ~np.isnan(a) & ~np.isnan(b)
    return float(np.polyfit(b[both] - np.median(b[both]), a[both] - np.median(a[both]), 1)[0])


def star_free_differences(a, b, level=215.0):
    """|a - b| over pixels both stacks agree are sky (star cores differ by OpenCV's 1/32 px rounding)."""
    both = ~np.isnan(a) & ~np.isnan(b) & (a < level) & (b < level)
    return both, np.abs(a[both].astype(np.float64) - b[both])


def test_background_stats_ignore_nan_and_handle_empty_images():
    img = np.random.default_rng(0).normal(1000, 30, (400, 600)).astype(np.float32)
    clean = _background_stats(img)
    img[:100] = np.nan
    img[::7, ::5] = np.nan
    level, noise = _background_stats(img)
    assert abs(level - clean[0]) < 3 and abs(noise - clean[1]) < 3
    assert _background_stats(np.full((40, 40), np.nan, np.float32)) == (0.0, 0.0)


def test_register_files_writes_aligned_frames_in_the_reference_geometry(calibrated, registered):
    result, out = registered
    assert [p.name for p in result.outputs] == [f"r_cal_Light_{i:02d}.fits" for i in range(10)]
    assert result.reference == 4 and result.reference_output == out / "r_cal_Light_04.fits" and not result.failed
    assert len(result.registrations) == 10
    reference = read_fits(result.reference_output).data
    np.testing.assert_array_equal(reference, read_fits(calibrated[4]).data)
    ref_stars = detect_stars(reference)
    first = read_fits(result.outputs[0])
    assert first.data.dtype == np.float32 and first.data.shape == SHAPE and np.isnan(first.data).any()
    filled = np.nan_to_num(first.data, nan=float(np.nanmedian(first.data)))
    dist, _ = cKDTree(ref_stars[:, :2]).query(detect_stars(filled)[:, :2])
    assert np.median(dist[dist < 1.0]) < 0.1 and (dist < 1.0).sum() > 40
    assert "registered to cal_Light_04.fits" in " ".join(map(str, first.header["HISTORY"]))
    assert "BZERO" not in first.header


def test_register_files_reports_failures_reference_choice_and_progress(data, tmp_path):
    noise = tmp_path / "Light_noise.fits"
    write_fits(noise, np.random.default_rng(1).normal(200, 20, SHAPE).clip(0, 65535).astype(np.uint16))
    stages = []
    result = register_files(data["lights"][:5] + [noise], tmp_path / "out", prefix="a_",
                            progress=lambda s, d, t: stages.append((s, d, t)))
    assert [p.name for p in result.failed and [f[0] for f in result.failed]] == ["Light_noise.fits"]
    assert len(result.outputs) == 5 and result.outputs[0].name == "a_Light_00.fits"
    assert result.reference == 2  # the middle of the frames that have stars
    assert {s for s, _, _ in stages} == {"analyze", "register"} and stages[-1] == ("register", 5, 5)
    with pytest.raises(RegistrationError):
        register_files(data["lights"][:5] + [noise], tmp_path / "out2", reference=5)
    with pytest.raises(ValueError, match="usable stars"):
        cube = tmp_path / "cube.fits"
        write_fits(cube, np.zeros((3,) + SHAPE, np.uint16))
        register_files([cube], tmp_path / "out3")


def test_register_files_can_be_cancelled_without_writing_everything(data, tmp_path):
    calls = []

    def stop(stage, done, total):
        calls.append(stage)
        if stage == "register":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        register_files(data["lights"], tmp_path / "c", progress=stop)
    assert len(list((tmp_path / "c").glob("*.fits"))) < len(data["lights"])


def test_stack_aligned_matches_the_one_pass_stack(calibrated, registered):
    result, _ = registered
    two_step = stack_aligned(result.outputs, reference=4, method="sigma", auto_winsorize=False)
    one_pass = stack_lights(calibrated, reference=4, method="sigma", auto_winsorize=False)
    assert two_step.method == "sigma" and len(two_step.used) == 10 and not two_step.failed and two_step.registrations == []
    both, diff = star_free_differences(two_step.data, one_pass.data)
    assert both.mean() > 0.9 and np.median(diff) < 0.05 and np.percentile(diff, 99.9) < 1.0
    assert abs(contrast_slope(two_step.data, one_pass.data) - 1.0) < 0.005
    cover = np.abs(two_step.coverage.astype(int) - one_pass.coverage)
    assert cover.max() <= 2 and (cover > 0).mean() < 0.01
    assert two_step.header["NCOMBINE"] == 10 and "aligned frames" in " ".join(map(str, two_step.header["HISTORY"]))


def test_registered_frames_record_their_pre_warp_statistics_and_the_stack_does_not_keep_them(registered, calibrated):
    result, _ = registered
    for path, source in zip(result.outputs, calibrated):
        header = read_fits(path).header
        level, noise = _background_stats(read_fits(source).data)
        assert header["ASKLOC"] == pytest.approx(level, rel=1e-6) and header["ASKSCL"] == pytest.approx(noise, rel=1e-6)
    warped = read_fits(result.outputs[0]).data
    assert _background_stats(warped)[1] < 0.97 * read_fits(result.outputs[0]).header["ASKSCL"]  # interpolation smooths noise
    header = stack_aligned(result.outputs, reference=4).header
    assert "ASKLOC" not in header and "ASKSCL" not in header


def test_stack_aligned_normalizes_with_the_recorded_statistics_when_present(tmp_path):
    pattern = np.random.default_rng(8).normal(0.0, 10.0, (50, 70)).astype(np.float32)
    level = 1000.0
    claims = [(level, 10.0), (level + 5.0, 20.0), (level, 10.0), (level, 10.0)]  # frame 1 claims twice the noise, +5 offset
    paths = []
    for i, (loc, scale) in enumerate(claims):
        paths.append(tmp_path / f"p{i}.fits")
        write_fits(paths[-1], level + pattern, {"ASKLOC": loc, "ASKSCL": scale})
    result = stack_aligned(paths, reference=0, method="mean")
    # frame 1 becomes (x - (level + 5)) * 10/20 + level = level + 0.5 * pattern - 2.5; the others are untouched
    expected = level + (3 * pattern + 0.5 * pattern) / 4 - 0.625
    np.testing.assert_allclose(result.data, expected, atol=1e-3)
    plain = [tmp_path / f"q{i}.fits" for i in range(4)]
    for path in plain:
        write_fits(path, level + pattern)  # no recorded values: measured from the (identical) data, so no change
    np.testing.assert_allclose(stack_aligned(plain, reference=0, method="mean").data, level + pattern, atol=1e-2)


def test_stack_aligned_ignores_nan_regions_and_normalizes(tmp_path):
    rng = np.random.default_rng(4)
    paths = []
    for i in range(12):
        img = rng.normal(500, 20, (60, 80)).astype(np.float32) + 30.0 * i
        if i < 4:
            img[10:30, 20:40] = np.nan
        paths.append(tmp_path / f"a{i:02d}.fits")
        write_fits(paths[-1], img)
    result = stack_aligned(paths, reference=6)
    assert result.method == "sigma" and (result.coverage[15:25, 25:35] == 8).all() and (result.coverage[40:50, :] == 12).all()
    assert not np.isnan(result.data).any()
    assert abs(float(np.median(result.data)) - (500 + 30 * 6)) < 8  # frames were matched to the reference level
    plain = stack_aligned(paths, reference=6, normalize=False)
    assert abs(float(np.median(plain.data)) - (500 + 30 * 5.5)) < 12
    assert abs(float(np.median(result.data)) - float(np.median(plain.data))) > 3


def test_stack_aligned_reports_bad_frames_and_validates(tmp_path):
    good = []
    for i in range(5):
        path = tmp_path / f"g{i}.fits"
        write_fits(path, np.random.default_rng(i).normal(500, 20, (40, 60)).astype(np.float32))
        good.append(path)
    empty = tmp_path / "empty.fits"
    write_fits(empty, np.full((40, 60), np.nan, np.float32))
    stages = []
    result = stack_aligned(good + [empty], progress=lambda s, d, t: stages.append(s))
    assert [(p.name, "no valid pixels" in r) for p, r in result.failed] == [("empty.fits", True)]
    assert len(result.used) == 5 and result.method == "winsorized" and {"analyze", "stack"} <= set(stages)
    with pytest.raises(ValueError, match="reference"):
        stack_aligned(good + [empty], reference=5)
    with pytest.raises(ValueError, match="no readable"):
        stack_aligned([empty])
    with pytest.raises(ValueError):
        stack_aligned([], method="sigma")
    with pytest.raises(ValueError):
        stack_aligned(good, method="magic")


def settings(**kw):
    return PipelineSettings(**kw)


@pytest.mark.parametrize("kind,frames", [("bias", "biases"), ("dark", "darks"), ("flat", "flats")])
def test_task_master_writes_the_master(data, tmp_path, kind, frames):
    events = []
    result = task_master(kind, data[frames], settings(), tmp_path / "m", progress=lambda *e: events.append(e))
    output = tmp_path / "m" / f"master_{kind}.fits"
    assert isinstance(result, StepResult) and result.kind == f"master:{kind}" and result.outputs == [output]
    assert result.open_path == output and output.exists() and "4/4장" in result.lines[0]
    assert {e[0] for e in events} == {kind} and events[-1][1:3] == (1, 1)
    expected = combine_frames(data[frames], auto_winsorize=True).data
    if kind != "flat":
        np.testing.assert_array_equal(read_fits(output).data, expected)
    else:
        assert read_fits(output).data.mean() == pytest.approx(1.0, abs=0.01)


def test_task_master_flat_removes_the_given_bias_and_reports_rejected_frames(data, tmp_path):
    bias = task_master("bias", data["biases"], settings(), tmp_path)
    bright = tmp_path / "Flat_bright.fits"
    write_fits(bright, np.full(SHAPE, 60000, np.uint16))
    with_bias = task_master("flat", data["flats"] + [bright], settings(), tmp_path / "f1", bias_master=bias.outputs[0])
    without = task_master("flat", data["flats"], settings(), tmp_path / "f2")
    assert any("바이어스 제거: master_bias.fits" in line for line in with_bias.lines)
    assert any("밝기 이상으로 제외: Flat_bright.fits" in line for line in with_bias.lines)
    a, b = read_fits(with_bias.outputs[0]).data, read_fits(without.outputs[0]).data
    assert not np.array_equal(a, b) and abs(float(a.mean()) - 1.0) < 0.01
    with pytest.raises(ValueError):
        task_master("flat", [], settings(), tmp_path)
    with pytest.raises(ValueError):
        task_master("light", data["flats"], settings(), tmp_path)


def test_task_calibrate_applies_the_chosen_masters(data, tmp_path):
    dark = task_master("dark", data["darks"], settings(), tmp_path).outputs[0]
    flat = task_master("flat", data["flats"], settings(), tmp_path).outputs[0]
    events = []
    result = task_calibrate(data["lights"][:3], {"dark": dark, "flat": flat, "bias": None}, settings(), tmp_path,
                            progress=lambda *e: events.append(e))
    assert [p.name for p in result.outputs] == [f"cal_Light_0{i}.fits" for i in range(3)]
    assert all(p.parent == tmp_path / "calibrated" for p in result.outputs) and result.open_path == result.outputs[0]
    expected = (read_fits(data["lights"][0]).data.astype(np.float32) - read_fits(dark).data) / read_fits(flat).data
    np.testing.assert_allclose(read_fits(result.outputs[0]).data, expected, rtol=1e-6)
    assert any("사용한 마스터" in line and "master_dark.fits" in line for line in result.lines)
    assert events[-1] == ("calibrate", 3, 3, "라이트 보정")
    only_flat = task_calibrate(data["lights"][:1], {"flat": flat}, settings(), tmp_path / "b")
    assert np.isfinite(read_fits(only_flat.outputs[0]).data).all()
    with pytest.raises(ValueError, match="마스터"):
        task_calibrate(data["lights"][:1], {"dark": None}, settings(), tmp_path)
    with pytest.raises(ValueError, match="라이트"):
        task_calibrate([], {"dark": dark}, settings(), tmp_path)
    small = tmp_path / "small.fits"
    write_fits(small, np.zeros((10, 10), np.float32))
    with pytest.raises(ValueError):
        task_calibrate(data["lights"][:1], {"dark": small}, settings(), tmp_path / "c")


def test_task_register_and_task_stack(data, tmp_path):
    result = task_register(data["lights"], settings(reference=2), tmp_path)
    assert result.kind == "register" and len(result.outputs) == 10 and result.outputs[0].parent == tmp_path / "registered"
    assert result.open_path == tmp_path / "registered" / "r_Light_02.fits" and "기준 프레임 #3" in result.lines[0]
    stacked = task_stack(result.outputs, settings(reference=2), tmp_path / "out" / "stack.fits")
    assert stacked.kind == "stack" and stacked.open_path == tmp_path / "out" / "stack.fits" and stacked.open_path.exists()
    assert "10/10장 (시그마 클리핑)" in stacked.lines[0]
    assert read_fits(stacked.open_path).data.shape == SHAPE
    with pytest.raises(ValueError, match="2장"):
        task_register(data["lights"][:1], settings(), tmp_path)
    with pytest.raises(ValueError, match="합성할"):
        task_stack([], settings(), tmp_path / "x.fits")


def test_the_step_by_step_chain_gives_the_same_picture_as_the_one_pass_run(data, tmp_path):
    dark = task_master("dark", data["darks"], settings(), tmp_path / "s").outputs[0]
    flat = task_master("flat", data["flats"], settings(), tmp_path / "s").outputs[0]
    calibrated = task_calibrate(data["lights"], {"dark": dark, "flat": flat}, settings(reference=4), tmp_path / "s")
    registered_frames = task_register(calibrated.outputs, settings(reference=4), tmp_path / "s")
    stacked = task_stack(registered_frames.outputs, settings(reference=4), tmp_path / "s" / "chain.fits")
    whole = run_pipeline(PipelineInputs(lights=data["lights"], darks=data["darks"], flats=data["flats"]),
                         settings(reference=4), tmp_path / "w" / "whole.fits")
    a, b = read_fits(stacked.open_path).data, read_fits(whole.output).data
    both, diff = star_free_differences(a, b)
    assert both.mean() > 0.9 and np.median(diff) < 0.05 and np.percentile(diff, 99.9) < 1.0
    assert abs(contrast_slope(a, b) - 1.0) < 0.005
    center = (slice(150, 350), slice(250, 550))
    assert abs(float(np.median(a[center])) - 200) < 3


def test_steps_report_cancel_and_leave_no_output(data, tmp_path):
    seen = []
    with pytest.raises(Cancelled):
        task_stack(data["lights"], settings(), tmp_path / "x.fits", progress=lambda *e: seen.append(e),
                   should_cancel=lambda: len(seen) >= 3)
    assert not (tmp_path / "x.fits").exists()
    seen.clear()
    with pytest.raises(Cancelled):
        task_master("dark", data["darks"], settings(), tmp_path, progress=lambda *e: seen.append(e),
                    should_cancel=lambda: len(seen) >= 2)
    assert not (tmp_path / "master_dark.fits").exists()


def test_pipeline_uses_master_files_for_kinds_without_frames(data, tmp_path):
    first = run_pipeline(PipelineInputs(lights=data["lights"], darks=data["darks"], flats=data["flats"],
                                        biases=data["biases"]), settings(reference=3), tmp_path / "a" / "stack.fits")
    masters = first.masters
    events = []
    second_inputs = PipelineInputs(lights=data["lights"], master_dark=masters["dark"], master_flat=masters["flat"])
    second = run_pipeline(second_inputs, settings(reference=3), tmp_path / "b" / "stack.fits",
                          progress=lambda *e: events.append(e))
    assert planned_stages(second_inputs) == ["dark", "flat", "analyze", "stack", "save"]
    assert [e[0] for e in events if e[0] in ("dark", "flat")][:1] == ["dark"] and "불러" in events[0][3]
    assert second.masters == {} and set(second.seconds) >= {"dark", "flat"}
    stack = read_fits(tmp_path / "b" / "stack.fits")
    assert "dark=master flat=master" in " ".join(map(str, stack.header["HISTORY"]))
    np.testing.assert_array_equal(read_fits(first.output).data, stack.data)  # bias was only used for the flat
    # frames win over a given master file
    mixed = run_pipeline(PipelineInputs(lights=data["lights"], darks=data["darks"], master_dark=tmp_path / "missing.fits"),
                         settings(), tmp_path / "c" / "stack.fits")
    assert mixed.frames_used == 10


def test_a_master_file_must_be_a_2d_image(data, tmp_path):
    cube = tmp_path / "cube.fits"
    write_fits(cube, np.zeros((3,) + SHAPE, np.float32))
    with pytest.raises(ValueError, match="모노"):
        run_pipeline(PipelineInputs(lights=data["lights"], master_dark=cube), settings(), tmp_path / "s.fits")


def test_task_registry_covers_every_step():
    assert set(TASKS) == {"pipeline", "master", "calibrate", "register", "stack", "background", "background_grid", "colour", "denoise", "solar", "sharpen"}
    assert TASKS["stack"] is task_stack and TASKS["pipeline"] is run_pipeline


def test_stacking_module_keeps_using_detect_stars_by_name(monkeypatch, data, tmp_path):
    # register_files and stack_lights share one analysis, and tests/tools patch `stacking.detect_stars`
    calls = []
    original = stacking.detect_stars
    monkeypatch.setattr(stacking, "detect_stars", lambda *a, **k: (calls.append(1), original(*a, **k))[1])
    register_files(data["lights"][:3], tmp_path)
    assert len(calls) == 3
