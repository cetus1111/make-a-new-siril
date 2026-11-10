"""Run tasks in a separate process.

The GUI stays responsive (star detection holds Python's GIL), a run can be cancelled, and all of the
job's memory is returned to the system when it ends. Events arrive through `TaskJob.poll()`:

    ("progress", stage, done, total, message)   ("done", result)
    ("cancelled",)                              ("error", summary, traceback)

Starting a fresh interpreter costs seconds (importing numpy, astropy, numba and OpenCV, loading the
compiled kernels). `prepare_worker()` starts a spare worker ahead of time that has already done all
that and waits for its job; `TaskJob.start()` uses it if there is one. Every worker serves exactly one
job and exits, so memory is still returned after each run, and an unused spare quits by itself after
`IDLE_SECONDS`.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from astrokit.pipeline import TASKS, Cancelled, PipelineInputs, PipelineSettings

_context = mp.get_context("spawn")
KILL_AFTER_SECONDS = 15.0
IDLE_SECONDS = 600.0
_FINAL = ("done", "cancelled", "error")


def _warm_up() -> None:
    """Load the compiled kernels (and start numba's thread pool) before the first job needs them."""
    import numpy as np

    from astrokit.calibration import _clip_mean, _sigma_clip_fast

    stack = np.zeros((5, 4, 4), np.float32)
    _sigma_clip_fast(stack, 3.0, 3.0, 10)
    _clip_mean(stack, 3.0, 3.0, 10, True)


def _run(events, cancel, task: str, args: tuple) -> None:
    def report(stage: str, done: int, total: int, message: str = "") -> None:
        events.put(("progress", stage, done, total, message))

    try:
        result = TASKS[task](*args, progress=report, should_cancel=cancel.is_set)
    except Cancelled:
        events.put(("cancelled",))
    except BaseException as error:  # the parent needs to hear about every failure
        events.put(("error", f"{type(error).__name__}: {error}", traceback.format_exc()))
    else:
        events.put(("done", result))


def _serve(requests, events, cancel, ready, idle_seconds: float) -> None:
    """Worker entry point: warm up unless a job is already waiting, then run the one job that arrives."""
    try:
        if requests.empty():
            _warm_up()
    except Exception:  # warming up is only an optimization
        pass
    ready.set()
    try:
        request = requests.get(timeout=idle_seconds)
    except queue.Empty:
        return
    if request is None:
        return
    task, args = request
    _run(events, cancel, task, args)


@dataclass
class _Worker:
    process: mp.Process
    requests: object
    events: object
    cancel: object
    ready: object
    created: float
    idle_seconds: float


def _spawn_worker() -> _Worker:
    requests, events, cancel, ready = _context.Queue(), _context.Queue(), _context.Event(), _context.Event()
    idle = IDLE_SECONDS
    process = _context.Process(target=_serve, args=(requests, events, cancel, ready, idle), daemon=True)
    process.start()
    return _Worker(process, requests, events, cancel, ready, time.monotonic(), idle)


_spare: _Worker | None = None


def prepare_worker() -> None:
    """Start a spare worker in the background if there is none (cheap to call repeatedly)."""
    global _spare
    if _spare is None or not _spare.process.is_alive():
        _spare = _spawn_worker()


def worker_status() -> str:
    """'none', 'warming' (started, still loading) or 'ready' (loaded and waiting for a job)."""
    if _spare is None or not _spare.process.is_alive():
        return "none"
    return "ready" if _spare.ready.is_set() else "warming"


def shutdown_workers() -> None:
    """Stop the spare worker (the application is closing)."""
    global _spare
    if _spare is not None:
        if _spare.process.is_alive():
            _spare.process.terminate()
        _spare = None


def _take_spare() -> _Worker | None:
    """The spare worker if it is alive and not about to time out; it is removed from the pool either way."""
    global _spare
    worker, _spare = _spare, None
    if worker is None:
        return None
    margin = min(30.0, 0.1 * worker.idle_seconds)
    if worker.process.is_alive() and time.monotonic() - worker.created < worker.idle_seconds - margin:
        return worker
    if worker.process.is_alive():
        worker.process.terminate()
    return None


class TaskJob:
    """Run one of `astrokit.pipeline.TASKS` ("pipeline", "master", "calibrate", "register", "stack") with `args`."""

    def __init__(self, task: str, args: tuple):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; choose from {tuple(TASKS)}")
        self._task, self._args = task, args
        self._process = None
        self._events = None
        self._cancel = None
        self._cancelled_at: float | None = None
        self._final = False

    def start(self) -> None:
        worker = _take_spare() or _spawn_worker()
        self._process, self._events, self._cancel = worker.process, worker.events, worker.cancel
        worker.requests.put((self._task, self._args))

    @property
    def finished(self) -> bool:
        return self._final

    def cancel(self) -> None:
        """Ask the worker to stop; if it has not stopped after KILL_AFTER_SECONDS it is killed."""
        if self._cancel is not None:
            self._cancel.set()
        if self._cancelled_at is None:
            self._cancelled_at = time.monotonic()

    def _drain(self) -> list[tuple]:
        events = []
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return events
            events.append(event)
            if event[0] in _FINAL:
                self._final = True

    def poll(self) -> list[tuple]:
        """New events since the last call (never blocks)."""
        if self._final or self._process is None:
            return []
        events = self._drain()
        if not self._final and not self._process.is_alive():
            time.sleep(0.05)  # the last event may still be in flight when the process has just exited
            events += self._drain()
            if not self._final:
                events.append(("error", f"작업 프로세스가 예기치 않게 종료되었습니다 (종료 코드 {self._process.exitcode})", ""))
                self._final = True
        if not self._final and self._cancelled_at is not None and time.monotonic() - self._cancelled_at > KILL_AFTER_SECONDS:
            self._process.terminate()
            events.append(("cancelled",))
            self._final = True
        if self._final:
            self._process.join(timeout=0.5)
        return events

    def terminate(self) -> None:
        if self._process is not None and self._process.is_alive():
            self._process.terminate()
        self._final = True


class PipelineJob(TaskJob):
    """The whole chain at once (`run_pipeline`)."""

    def __init__(self, inputs: PipelineInputs, settings: PipelineSettings, output: str | Path):
        super().__init__("pipeline", (inputs, settings, Path(output)))
