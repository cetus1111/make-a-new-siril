"""Run the pipeline in a separate process.

The GUI stays responsive (star detection holds Python's GIL), a run can be cancelled, and all of the
job's memory is returned to the system when it ends. Events arrive through `PipelineJob.poll()`:

    ("progress", stage, done, total, message)   ("done", PipelineResult)
    ("cancelled",)                              ("error", summary, traceback)
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from pathlib import Path

from astrokit.pipeline import TASKS, Cancelled, PipelineInputs, PipelineSettings

_context = mp.get_context("spawn")
KILL_AFTER_SECONDS = 15.0
_FINAL = ("done", "cancelled", "error")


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


class TaskJob:
    """Run one of `astrokit.pipeline.TASKS` ("pipeline", "master", "calibrate", "register", "stack") with `args`."""

    def __init__(self, task: str, args: tuple):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; choose from {tuple(TASKS)}")
        self._events = _context.Queue()
        self._cancel = _context.Event()
        self._process = _context.Process(target=_run, args=(self._events, self._cancel, task, args), daemon=True)
        self._cancelled_at: float | None = None
        self._final = False

    def start(self) -> None:
        self._process.start()

    @property
    def finished(self) -> bool:
        return self._final

    def cancel(self) -> None:
        """Ask the worker to stop; if it has not stopped after KILL_AFTER_SECONDS it is killed."""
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
        if self._final:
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
        if self._process.is_alive():
            self._process.terminate()
        self._final = True


class PipelineJob(TaskJob):
    """The whole chain at once (`run_pipeline`)."""

    def __init__(self, inputs: PipelineInputs, settings: PipelineSettings, output: str | Path):
        super().__init__("pipeline", (inputs, settings, Path(output)))
