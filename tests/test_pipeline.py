import numpy as np
import pytest
from synthetic import make_dataset
from test_stacking import SHAPE

import astrokit.stacking as stacking
from astrokit.calibration import combine_frames
from astrokit.io import read_fits, write_fits
from astrokit.pipeline import STAGES, Cancelled, PipelineInputs, PipelineSettings, planned_stages, run_pipeline


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("raw"), n_lights=8)


def inputs_of(data, **drop):
    parts = dict(lights=data["lights"], darks=data["darks"], flats=data["flats"], biases=data["biases"])
    parts.update({k: [] for k in drop})
    return PipelineInputs(**parts)


def test_full_pipeline_writes_the_stack_and_masters(data, tmp_path):
    output = tmp_path / "out" / "stack.fits"
    result = run_pipeline(inputs_of(data), PipelineSettings(reference=3), output)
    assert output.exists() and result.output == output and result.shape == SHAPE
    assert result.frames_used == result.frames_total == 8 and not result.failed
    assert result.method == "winsorized" and result.reference == 3
    assert set(result.masters) == {"bias", "dark", "flat"}
    assert all(p.exists() and p.parent == output.parent and p.name == f"master_{k}.fits" for k, p in result.masters.items())
    assert {"bias", "dark", "flat", "stack", "save", "total"} <= set(result.seconds)
    stack = read_fits(output)
    assert stack.data.dtype == np.float32 and stack.data.shape == SHAPE and stack.header["NCOMBINE"] == 8
    assert "calibration: bias=4 dark=4 flat=4" in " ".join(map(str, stack.header["HISTORY"]))
    center = stack.data[150:350, 250:550]
    assert abs(float(np.median(center)) - 200) < 3  # bias, dark and flat removed: the sky level is back
    assert read_fits(result.masters["flat"]).data.mean() == pytest.approx(1.0, abs=0.01)


def test_progress_visits_the_planned_stages_in_order(data, tmp_path):
    events = []
    run_pipeline(inputs_of(data), PipelineSettings(), tmp_path / "s.fits", progress=lambda *e: events.append(e))
    order = []
    for stage, *_ in events:
        if not order or order[-1] != stage:
            order.append(stage)
    assert order == list(STAGES) == planned_stages(inputs_of(data))
    assert all(0 <= done <= total for _, done, total, _ in events)
    assert all(message for *_, message in events)
    assert planned_stages(inputs_of(data, biases=1)) == ["dark", "flat", "analyze", "stack", "save"]
    assert planned_stages(PipelineInputs(lights=data["lights"])) == ["analyze", "stack", "save"]


def test_lights_alone_and_masters_not_saved(data, tmp_path):
    result = run_pipeline(PipelineInputs(lights=data["lights"]), PipelineSettings(save_masters=False), tmp_path / "x" / "a.fits")
    assert result.frames_used == 8 and result.masters == {} and "dark" not in result.seconds
    assert not list((tmp_path / "x").glob("master_*"))
    with_masters = run_pipeline(inputs_of(data), PipelineSettings(save_masters=False), tmp_path / "y.fits")
    assert with_masters.masters == {}


def test_method_and_alignment_settings_reach_the_stack(data, tmp_path):
    result = run_pipeline(inputs_of(data), PipelineSettings(method="mean", model="shift", interpolation="cubic",
                                                            normalize=False), tmp_path / "m.fits")
    assert result.method == "mean" and read_fits(tmp_path / "m.fits").data.shape == SHAPE


@pytest.mark.parametrize("cancel_after", [1, 3, 6, 12])
def test_cancel_stops_the_run_and_leaves_no_output(data, tmp_path, cancel_after):
    events = []
    output = tmp_path / "c.fits"
    with pytest.raises(Cancelled):
        run_pipeline(inputs_of(data), PipelineSettings(), output, progress=lambda *e: events.append(e),
                     should_cancel=lambda: len(events) >= cancel_after)
    assert len(events) == cancel_after and not output.exists()


def test_cancelling_during_analysis_does_not_analyse_every_frame(data, tmp_path, monkeypatch):
    calls = []
    original = stacking.detect_stars
    monkeypatch.setattr(stacking, "detect_stars", lambda *a, **k: (calls.append(1), original(*a, **k))[1])
    stage_log = []

    def progress(stage, done, total, message):
        stage_log.append(stage)

    with pytest.raises(Cancelled):
        run_pipeline(PipelineInputs(lights=data["lights"]), PipelineSettings(), tmp_path / "d.fits", progress=progress,
                     should_cancel=lambda: stage_log.count("analyze") >= 2)
    assert len(calls) < 8


def test_unusable_frames_are_reported_not_fatal(data, tmp_path):
    lights = list(data["lights"])
    noise_frame = tmp_path / "Light_noise.fits"
    write_fits(noise_frame, np.random.default_rng(1).normal(200, 20, SHAPE).clip(0, 65535).astype(np.uint16))
    result = run_pipeline(PipelineInputs(lights=lights + [noise_frame], darks=data["darks"]),
                          PipelineSettings(reference=2), tmp_path / "f.fits")
    assert result.frames_total == 9 and result.frames_used == 8
    assert [name for name, _ in result.failed] == ["Light_noise.fits"]


def test_flat_with_an_overexposed_frame_is_reported_as_rejected(data, tmp_path):
    flats = list(data["flats"])
    bad = tmp_path / "Flat_bright.fits"
    write_fits(bad, np.full(SHAPE, 60000, np.uint16))
    result = run_pipeline(PipelineInputs(lights=data["lights"], flats=flats + [bad], biases=data["biases"]),
                          PipelineSettings(), tmp_path / "g.fits")
    assert result.rejected == {"flat": ["Flat_bright.fits"]}


def test_errors_are_clear(data, tmp_path):
    with pytest.raises(ValueError, match="라이트"):
        run_pipeline(PipelineInputs(lights=[]), PipelineSettings(), tmp_path / "e.fits")
    small = tmp_path / "small.fits"
    write_fits(small, np.zeros((10, 10), np.uint16))
    with pytest.raises(ValueError, match="shape"):
        run_pipeline(PipelineInputs(lights=data["lights"], darks=[small]), PipelineSettings(), tmp_path / "e.fits")
    cube = tmp_path / "cube.fits"
    write_fits(cube, np.zeros((3,) + SHAPE, np.uint16))
    with pytest.raises(ValueError, match="usable stars"):
        run_pipeline(PipelineInputs(lights=[cube]), PipelineSettings(), tmp_path / "e.fits")


def test_combine_frames_reports_progress_and_can_be_aborted(data):
    seen = []
    combine_frames(data["darks"], max_strip_bytes=1, progress=lambda stage, done, total: seen.append((stage, done, total)))
    assert len(seen) == SHAPE[0] and seen[0] == ("combine", 1, SHAPE[0]) and seen[-1] == ("combine", SHAPE[0], SHAPE[0])
    count = []

    def abort(stage, done, total):
        count.append(done)
        if len(count) == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        combine_frames(data["darks"], max_strip_bytes=1, progress=abort)
    assert len(count) == 3
