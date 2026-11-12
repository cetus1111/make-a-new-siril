"""Running one job after another for several selected library images (a mixin for the panels that work on the library).

A panel builds one `BatchJob` per selected image and calls `_start_batch`. The jobs run one at a time in worker processes
(only one job runs in the whole window anyway). To the rest of the window the batch is a single run: `runningChanged` is
emitted once when it starts and once when it ends, and `running` stays true while jobs follow each other. A job that fails
or is cancelled ends the batch; what was finished before it is kept.

The panel provides: `_job`, `_timer`, `status`, `progress`, `cancel_button`, `runningChanged`, `log`, `_weights`, `_stage`,
`_started`, `_on_progress`, `_on_done`, `_sync_buttons`, `_log`, and the hooks `_make_job(task, args)` and `_prepare_worker()`
(they live in the panel's module so that tests can replace the worker machinery there).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtWidgets import QMessageBox


@dataclass
class BatchJob:
    title: str  # "배경 추출"
    source: Path
    targets: list[Path]  # the files the job will write (for the overwrite question)
    task: str  # name in astrokit.pipeline.TASKS
    args: tuple
    weights: dict = field(default_factory=dict)  # stage weights for the progress bar


class BatchMixin:
    def _init_batch(self) -> None:
        self._queue: list[BatchJob] = []
        self._batch_total = 0
        self._batch_done = 0

    # -- helpers for the panel's own progress code ------------------------------------------------------------

    def _batch_prefix(self) -> str:
        """'[2/5] ' while several images are processed, else nothing."""
        return f"[{min(self._batch_done + 1, self._batch_total)}/{self._batch_total}] " if self._batch_total > 1 else ""

    def _set_progress(self, fraction: float) -> None:
        """Set the progress bar from the finished part of the current job (0..1), counting the jobs already done."""
        total = max(1, self._batch_total)
        self.progress.setValue(round(1000 * (self._batch_done + max(0.0, min(1.0, fraction))) / total))

    # -- running ------------------------------------------------------------------------------------------------

    def _start_batch(self, jobs: list[BatchJob]) -> None:
        existing = [p for job in jobs for p in job.targets if p.exists()]
        if existing:
            what = existing[0].name if len(existing) == 1 else f"{existing[0].name} 외 {len(existing) - 1}개 파일"
            if QMessageBox.question(self, "덮어쓰기", f"{what}이(가) 이미 있습니다. 덮어쓸까요?") != QMessageBox.StandardButton.Yes:
                return
        self.log.clear()
        self._queue = list(jobs)
        self._batch_total, self._batch_done = len(jobs), 0
        self._next_job()
        self.progress.setValue(0)
        self.status.setText(f"{self._batch_prefix()}작업 프로세스를 준비하는 중…")
        self._sync_buttons()
        self._timer.start()
        self.runningChanged.emit(True)

    def _next_job(self) -> None:
        job = self._queue.pop(0)
        self._log(f"{self._batch_prefix()}시작: {job.title} — {job.source.name}")
        self._weights = dict(job.weights)
        self._stage = ""
        self._started = time.monotonic()
        self.status.setText(f"{self._batch_prefix()}시작하는 중…")
        self._job = self._make_job(job.task, job.args)
        self._job.start()

    def _poll(self) -> None:
        if self._job is None:
            return
        for event in self._job.poll():
            kind = event[0]
            if kind == "progress":
                self._on_progress(*event[1:])
            elif kind == "done":
                more = bool(self._queue)
                elapsed = time.monotonic() - self._started
                self._finish(f"완료 ({elapsed:.0f}초)" if self._batch_total <= 1 else f"{self._batch_done + 1}/{self._batch_total}개 완료",
                             more=more)
                self._on_done(event[1])
                self._batch_done += 1
                if more:
                    self._next_job()
                else:
                    if self._batch_total > 1:
                        self.status.setText(f"완료: 이미지 {self._batch_total}개")
                        self._log(f"✔ 이미지 {self._batch_total}개를 모두 처리했습니다")
                    self._batch_total = self._batch_done = 0
            elif kind == "cancelled":
                self._abort("취소됨")
                self._log("취소되었습니다." + (f" ({self._batch_done}개는 이미 끝났습니다)" if self._batch_done else ""))
            elif kind == "error":
                self._abort("오류")
                self._log(f"오류: {event[1]}")
                if event[2]:
                    self._log(event[2])
                QMessageBox.critical(self, "작업 실패", event[1])

    def _abort(self, status: str) -> None:
        self._queue.clear()
        self._finish(status)
        self._batch_total = self._batch_done = 0

    def _finish(self, status: str, more: bool = False) -> None:
        """End of one job. `more`: another job follows at once, so the window is not told that the work has stopped."""
        self._timer.stop()
        self._job = None
        self.status.setText(status)
        if more:
            self._timer.start()
            return
        self._sync_buttons()
        self.runningChanged.emit(False)
        self._prepare_worker()

    def cancel(self) -> None:
        self._queue.clear()  # no further jobs after the current one
        if self._job is not None:
            self._job.cancel()
            self.cancel_button.setEnabled(False)
            self.status.setText("취소하는 중…")

    def shutdown(self) -> None:
        """Stop a running job at once (the window is closing)."""
        self._timer.stop()
        self._queue.clear()
        if self._job is not None:
            self._job.terminate()
            self._job = None
