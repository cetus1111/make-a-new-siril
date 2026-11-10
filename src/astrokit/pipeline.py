"""End-to-end processing: master bias/dark/flat, then calibrate, register and stack the lights, then save.

There is no Qt here, so this runs in a worker process (see `astrokit.jobs`) or from a script.
Progress callbacks receive (stage, done, total, message); `should_cancel` is polled from them and
from the library's own progress hooks, and `Cancelled` is raised when it returns True.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from astrokit.calibration import combine_frames, make_master_flat
from astrokit.io import write_fits
from astrokit.stacking import stack_lights

STAGES = ("bias", "dark", "flat", "analyze", "stack", "save")
Progress = Callable[[str, int, int, str], None]


class Cancelled(Exception):
    """Raised inside a running pipeline when the user cancels."""


@dataclass
class PipelineInputs:
    lights: list[Path]
    darks: list[Path] = field(default_factory=list)
    flats: list[Path] = field(default_factory=list)
    biases: list[Path] = field(default_factory=list)


@dataclass
class PipelineSettings:
    method: str = "sigma"
    sigma_low: float = 3.0
    sigma_high: float = 3.0
    auto_winsorize: bool = True
    model: str = "similarity"
    interpolation: str = "lanczos"
    normalize: bool = True
    reference: int | None = None
    save_masters: bool = True
    workers: int | None = None


@dataclass
class PipelineResult:
    output: Path
    masters: dict[str, Path]
    frames_used: int
    frames_total: int
    failed: list[tuple[str, str]]
    rejected: dict[str, list[str]]
    method: str
    reference: int
    seconds: dict[str, float]
    shape: tuple[int, int]


def planned_stages(inputs: PipelineInputs) -> list[str]:
    """The stages a run with these inputs goes through, in order."""
    present = {"bias": inputs.biases, "dark": inputs.darks, "flat": inputs.flats}
    return [s for s in STAGES if s not in present or present[s]]


def run_pipeline(
    inputs: PipelineInputs,
    settings: PipelineSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> PipelineResult:
    if not inputs.lights:
        raise ValueError("라이트 프레임이 없습니다")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seconds: dict[str, float] = {}
    masters: dict[str, Path] = {}
    rejected: dict[str, list[str]] = {}

    def report(stage: str, done: int, total: int, message: str = "") -> None:
        if should_cancel and should_cancel():
            raise Cancelled()
        if progress:
            progress(stage, done, total, message)

    clip = dict(method=settings.method, sigma_low=settings.sigma_low, sigma_high=settings.sigma_high,
                auto_winsorize=settings.auto_winsorize, workers=settings.workers)

    def build(stage: str, label: str, paths: list[Path], **extra):
        began = time.perf_counter()
        report(stage, 0, 1, f"{label} 합성 중 ({len(paths)}장)")
        builder = make_master_flat if stage == "flat" else combine_frames
        master = builder(paths, progress=lambda _s, done, total: report(stage, done, total, f"{label} 합성 중"),
                         **clip, **extra)
        seconds[stage] = time.perf_counter() - began
        if master.rejected:
            rejected[stage] = [p.name for p in master.rejected]
        if settings.save_masters:
            masters[stage] = output.parent / f"master_{stage}.fits"
            write_fits(masters[stage], master.data, master.header)
        return master

    bias = build("bias", "마스터 바이어스", inputs.biases) if inputs.biases else None
    dark = build("dark", "마스터 다크", inputs.darks) if inputs.darks else None
    flat = (build("flat", "마스터 플랫", inputs.flats, bias=None if bias is None else bias.data)
            if inputs.flats else None)

    began = time.perf_counter()
    labels = {"analyze": "별 검출·정렬 계산", "stack": "합성"}
    report("analyze", 0, len(inputs.lights), labels["analyze"])
    result = stack_lights(
        inputs.lights,
        dark=None if dark is None else dark.data,
        bias=None if bias is None else bias.data,
        flat=None if flat is None else flat.data,
        reference=settings.reference,
        model=settings.model,
        interpolation=settings.interpolation,
        normalize=settings.normalize,
        progress=lambda stage, done, total: report(stage, done, total, labels[stage]),
        **clip,
    )
    seconds["stack"] = time.perf_counter() - began

    report("save", 0, 1, "저장 중")
    began = time.perf_counter()
    header = result.header
    header["HISTORY"] = f"astrokit calibration: bias={len(inputs.biases)} dark={len(inputs.darks)} flat={len(inputs.flats)}"
    write_fits(output, result.data, header)
    seconds["save"] = time.perf_counter() - began
    seconds["total"] = time.perf_counter() - started
    report("save", 1, 1, "저장 완료")
    return PipelineResult(
        output=output,
        masters=masters,
        frames_used=len(result.used),
        frames_total=len(inputs.lights),
        failed=[(path.name, reason) for path, reason in result.failed],
        rejected=rejected,
        method=result.method,
        reference=result.reference,
        seconds=seconds,
        shape=tuple(result.data.shape),
    )
