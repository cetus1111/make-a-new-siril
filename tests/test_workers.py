import time

import pytest
from synthetic import make_dataset

from astrokit import jobs
from astrokit.jobs import PipelineJob, TaskJob
from astrokit.pipeline import PipelineInputs, PipelineSettings


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("workers_raw"), n_lights=4, n_bias=2, n_dark=2, n_flat=2)


@pytest.fixture(autouse=True)
def clean_pool():
    jobs.shutdown_workers()
    yield
    jobs.shutdown_workers()


def wait_for(predicate, limit=90.0):
    deadline = time.monotonic() + limit
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.05)


def run_to_the_end(job, limit=180.0):
    events = []
    wait_for(lambda: events.extend(job.poll()) or job.finished, limit)
    return events


def small_job(data, tmp_path, name="s.fits"):
    return PipelineJob(PipelineInputs(lights=data["lights"][:3]), PipelineSettings(), tmp_path / name)


def first_event_latency(job):
    began = time.perf_counter()
    job.start()
    seen = []
    wait_for(lambda: seen.extend(job.poll()) or any(e[0] == "progress" for e in seen), 120)
    latency = time.perf_counter() - began
    run_to_the_end(job)
    return latency


def test_a_prepared_worker_becomes_ready_and_is_used_by_the_next_job(data, tmp_path):
    assert jobs.worker_status() == "none"
    jobs.prepare_worker()
    assert jobs.worker_status() in ("warming", "ready")
    pid = jobs._spare.process.pid
    wait_for(lambda: jobs.worker_status() == "ready")
    jobs.prepare_worker()  # already there: no second process
    assert jobs._spare.process.pid == pid
    job = small_job(data, tmp_path)
    job.start()
    assert job._process.pid == pid and jobs.worker_status() == "none"  # the spare was taken
    assert run_to_the_end(job)[-1][0] == "done"
    job._process.join(timeout=15)
    assert not job._process.is_alive()  # one job per worker: its memory goes back to the system


def test_a_warm_worker_reports_its_first_stage_much_sooner_than_a_cold_start(data, tmp_path):
    cold = first_event_latency(small_job(data, tmp_path, "cold.fits"))
    jobs.prepare_worker()
    wait_for(lambda: jobs.worker_status() == "ready")
    warm = first_event_latency(small_job(data, tmp_path, "warm.fits"))
    assert warm < 1.5 and warm < cold / 2, f"cold {cold:.2f} s, warm {warm:.2f} s"


def test_a_worker_asked_to_start_while_still_warming_skips_the_warm_up(data, tmp_path):
    jobs.prepare_worker()
    job = small_job(data, tmp_path)
    job.start()  # the request is already queued when the worker finishes importing
    assert run_to_the_end(job)[-1][0] == "done"


def test_a_dead_spare_is_replaced_and_a_stale_one_is_not_used(data, tmp_path):
    jobs.prepare_worker()
    dead = jobs._spare
    wait_for(lambda: jobs.worker_status() == "ready")
    dead.process.terminate()
    dead.process.join(timeout=15)
    assert jobs.worker_status() == "none"
    jobs.prepare_worker()
    assert jobs._spare is not dead and jobs._spare.process.is_alive()

    stale = jobs._spare
    stale.created -= stale.idle_seconds  # pretend it is about to give up waiting
    job = small_job(data, tmp_path)
    job.start()
    assert job._process.pid != stale.process.pid
    assert run_to_the_end(job)[-1][0] == "done"
    stale.process.join(timeout=15)
    assert not stale.process.is_alive()  # the stale one was stopped, not left behind


def test_an_unused_spare_quits_by_itself_after_the_idle_time(monkeypatch):
    monkeypatch.setattr(jobs, "IDLE_SECONDS", 2.0)
    jobs.prepare_worker()
    process = jobs._spare.process
    wait_for(lambda: not process.is_alive(), limit=90)  # its start-up time plus the idle time
    assert jobs.worker_status() == "none"


def test_shutdown_stops_the_spare_and_can_be_repeated():
    jobs.prepare_worker()
    process = jobs._spare.process
    jobs.shutdown_workers()
    process.join(timeout=15)
    assert not process.is_alive() and jobs.worker_status() == "none"
    jobs.shutdown_workers()


def test_a_job_that_was_never_started_is_inert():
    job = TaskJob("stack", ([], PipelineSettings(), "x.fits"))
    assert job.poll() == [] and not job.finished
    job.cancel()
    job.terminate()
    assert job.finished and job.poll() == []
    with pytest.raises(ValueError, match="unknown task"):
        TaskJob("polish", ())
