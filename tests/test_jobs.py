import time

import pytest
from synthetic import make_dataset

from astrokit.jobs import PipelineJob
from astrokit.pipeline import PipelineInputs, PipelineResult, PipelineSettings


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("jobs_raw"), n_lights=10)


def run_to_the_end(job, limit=180.0, on_event=None):
    events = []
    deadline = time.monotonic() + limit
    while not job.finished:
        assert time.monotonic() < deadline, f"job did not finish within {limit} s; events so far: {events[-3:]}"
        for event in job.poll():
            events.append(event)
            if on_event:
                on_event(event)
        time.sleep(0.05)
    return events


def test_job_runs_in_another_process_and_reports(data, tmp_path):
    output = tmp_path / "out" / "stack.fits"
    job = PipelineJob(PipelineInputs(lights=data["lights"], darks=data["darks"], flats=data["flats"]),
                      PipelineSettings(), output)
    job.start()
    events = run_to_the_end(job)
    kinds = [e[0] for e in events]
    assert kinds[-1] == "done" and kinds.count("done") == 1 and "progress" in kinds
    result = events[-1][1]
    assert isinstance(result, PipelineResult) and result.output == output and output.exists()
    assert result.frames_used == 10 and result.method == "sigma"
    stages = [e[1] for e in events if e[0] == "progress"]
    assert stages[0] == "dark" and stages[-1] == "save"
    assert job.finished and job.poll() == []


def test_cancel_ends_the_job_without_output(data, tmp_path):
    output = tmp_path / "cancelled.fits"
    job = PipelineJob(PipelineInputs(lights=data["lights"], darks=data["darks"]), PipelineSettings(), output)
    job.start()
    cancelled = []

    def on_event(event):
        if event[0] == "progress" and not cancelled:
            cancelled.append(True)
            job.cancel()

    events = run_to_the_end(job, on_event=on_event)
    assert events[-1] == ("cancelled",) and not output.exists()


def test_errors_inside_the_job_are_reported_with_a_traceback(data, tmp_path):
    job = PipelineJob(PipelineInputs(lights=[tmp_path / "missing.fits"] + data["lights"][:2]), PipelineSettings(),
                      tmp_path / "e.fits")
    job.start()
    events = run_to_the_end(job)
    assert events[-1][0] == "error"
    assert "missing" in events[-1][1].lower() or "no such file" in events[-1][1].lower()
    assert "Traceback" in events[-1][2]


def test_a_crashed_worker_is_reported(data, tmp_path):
    job = PipelineJob(PipelineInputs(lights=data["lights"]), PipelineSettings(), tmp_path / "x.fits")
    job.start()
    time.sleep(0.5)
    job._process.terminate()  # simulate the worker dying (e.g. out of memory)
    events = run_to_the_end(job, limit=60)
    assert events[-1][0] == "error" and "종료" in events[-1][1]


def test_an_unresponsive_worker_is_killed_after_the_cancel_timeout(data, tmp_path, monkeypatch):
    import astrokit.jobs as jobs

    monkeypatch.setattr(jobs, "KILL_AFTER_SECONDS", 0.0)
    job = PipelineJob(PipelineInputs(lights=data["lights"]), PipelineSettings(), tmp_path / "k.fits")
    job.start()
    time.sleep(0.3)
    job.cancel()
    events = run_to_the_end(job, limit=60)
    assert events[-1][0] in ("cancelled", "done")
    assert not job._process.is_alive()


def test_terminate_stops_the_process_and_marks_the_job_finished(data, tmp_path):
    job = PipelineJob(PipelineInputs(lights=data["lights"]), PipelineSettings(), tmp_path / "t.fits")
    job.start()
    time.sleep(0.3)
    job.terminate()
    assert job.finished
    job._process.join(timeout=10)
    assert not job._process.is_alive()
