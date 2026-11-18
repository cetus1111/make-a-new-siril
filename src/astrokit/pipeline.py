"""Processing tasks: the whole chain at once, or each step on its own (Siril style).

There is no Qt here, so tasks run in a worker process (see `astrokit.jobs`) or from a script.
Every task takes `progress(stage, done, total, message)` and `should_cancel()`; `Cancelled` is raised
(from the progress hooks too) when `should_cancel` returns True.

- `run_pipeline`: masters -> calibrate, register and stack in one pass -> save, without intermediate files.
- `task_master`, `task_calibrate`, `task_register`, `task_stack`: the same work as separate steps that
  write their results to disk, so any step can be repeated or started from existing files.
- `task_background`: sky-gradient removal on a finished image (see `astrokit.background`).
- `task_solar`: align and stack the frames of a solar video (see `astrokit.solar`).
- `task_sharpen`: Richardson-Lucy deconvolution of a finished image (see `astrokit.sharpen`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from astrokit.background import BackgroundGrid, BackgroundSettings, compute_grid, extract_background, extract_from_grid
from astrokit.calibration import calibrate_files, combine_frames, make_master_flat
from astrokit.colour import ColourSettings, balance_colour
from astrokit.denoise import DenoiseSettings, denoise_image
from astrokit.io import count_frames, read_fits, write_fits
from astrokit.sharpen import SharpenSettings, sharpen_image
from astrokit.solar import SolarSettings, stack_solar
from astrokit.stacking import register_files, stack_aligned, stack_lights

STAGES = ("bias", "dark", "flat", "analyze", "stack", "save")
KIND_LABELS = {"bias": "마스터 바이어스", "dark": "마스터 다크", "flat": "마스터 플랫"}
METHOD_LABELS = {"sigma": "시그마 클리핑", "winsorized": "윈저라이즈드 시그마", "mean": "평균", "median": "중앙값"}
Progress = Callable[[str, int, int, str], None]


class Cancelled(Exception):
    """Raised inside a running task when the user cancels."""


@dataclass
class PipelineInputs:
    lights: list[Path]
    darks: list[Path] = field(default_factory=list)
    flats: list[Path] = field(default_factory=list)
    biases: list[Path] = field(default_factory=list)
    master_bias: Path | None = None  # used when there are no bias frames
    master_dark: Path | None = None
    master_flat: Path | None = None


@dataclass
class PipelineSettings:
    method: str = "sigma"
    sigma_low: float = 3.0
    sigma_high: float = 3.0
    auto_winsorize: bool = True
    model: str = "similarity"
    interpolation: str = "lanczos"
    normalize: bool = True
    bayer: str = "auto"  # colour cameras: "auto" (BAYERPAT header), "off" (stack as mono) or RGGB/GRBG/GBRG/BGGR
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


@dataclass
class StepResult:
    kind: str  # "master:bias", "master:dark", "master:flat", "calibrate", "register", "stack" or "background"
    outputs: list[Path]
    open_path: Path | None  # the file worth showing in the viewer
    lines: list[str]  # summary for the log
    failed: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0
    data: object = None  # a result that is not a file (the sample grid of "background_grid")


def planned_stages(inputs: PipelineInputs) -> list[str]:
    """The stages a full run with these inputs goes through, in order."""
    present = {"bias": inputs.biases or inputs.master_bias, "dark": inputs.darks or inputs.master_dark,
               "flat": inputs.flats or inputs.master_flat}
    return [s for s in STAGES if s not in present or present[s]]


def _reporter(progress: Progress | None, should_cancel: Callable[[], bool] | None):
    def report(stage: str, done: int, total: int, message: str = "") -> None:
        if should_cancel and should_cancel():
            raise Cancelled()
        if progress:
            progress(stage, done, total, message)

    return report


def _load_master(path: Path, label: str) -> np.ndarray:
    data = np.asarray(read_fits(path).data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"{path.name}: {label}은(는) 모노(2D) 이미지여야 합니다")
    return data


def _clip_options(settings: PipelineSettings) -> dict:
    return dict(method=settings.method, sigma_low=settings.sigma_low, sigma_high=settings.sigma_high,
                auto_winsorize=settings.auto_winsorize, workers=settings.workers)


def _build_master(kind: str, paths, settings: PipelineSettings, report, **extra):
    label = KIND_LABELS[kind]
    report(kind, 0, 1, f"{label} 합성 중 ({len(paths)}장)")
    builder = make_master_flat if kind == "flat" else combine_frames
    if kind == "flat":  # a mosaic flat keeps the lights' colour balance only if each CFA phase is normalized alone
        extra.setdefault("equalize_cfa", {"auto": None, "off": False}.get(str(settings.bayer).lower(), True))
    return builder([Path(p) for p in paths],
                   progress=lambda _s, done, total: report(kind, done, total, f"{label} 합성 중"),
                   **_clip_options(settings), **extra)


def run_pipeline(
    inputs: PipelineInputs,
    settings: PipelineSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> PipelineResult:
    """Everything at once. A kind with frames is built from them; otherwise its master file (if given) is loaded."""
    if not inputs.lights:
        raise ValueError("라이트 프레임이 없습니다")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seconds: dict[str, float] = {}
    masters: dict[str, Path] = {}
    rejected: dict[str, list[str]] = {}
    report = _reporter(progress, should_cancel)

    def master_array(kind: str, frames, master_path, **extra):
        began = time.perf_counter()
        if frames:
            master = _build_master(kind, frames, settings, report, **extra)
            seconds[kind] = time.perf_counter() - began
            if master.rejected:
                rejected[kind] = [p.name for p in master.rejected]
            if settings.save_masters:
                masters[kind] = output.parent / f"master_{kind}.fits"
                write_fits(masters[kind], master.data, master.header)
            return master.data
        if master_path:
            report(kind, 0, 1, f"{KIND_LABELS[kind]} 불러오는 중")
            data = _load_master(Path(master_path), KIND_LABELS[kind])
            seconds[kind] = time.perf_counter() - began
            report(kind, 1, 1, f"{KIND_LABELS[kind]} 불러옴")
            return data
        return None

    bias = master_array("bias", inputs.biases, inputs.master_bias)
    dark = master_array("dark", inputs.darks, inputs.master_dark)
    flat = master_array("flat", inputs.flats, inputs.master_flat, bias=bias)

    began = time.perf_counter()
    labels = {"analyze": "별 검출·정렬 계산", "stack": "합성"}
    report("analyze", 0, len(inputs.lights), labels["analyze"])
    result = stack_lights(
        inputs.lights, dark=dark, bias=bias, flat=flat,
        reference=settings.reference, model=settings.model, interpolation=settings.interpolation,
        normalize=settings.normalize, bayer=settings.bayer,
        progress=lambda stage, done, total: report(stage, done, total, labels[stage]),
        **_clip_options(settings),
    )
    seconds["stack"] = time.perf_counter() - began

    report("save", 0, 1, "저장 중")
    began = time.perf_counter()
    header = result.header

    def source(frames, master_path) -> str:
        return str(len(frames)) if frames else ("master" if master_path else "0")

    header["HISTORY"] = (f"astrokit calibration: bias={source(inputs.biases, inputs.master_bias)} "
                         f"dark={source(inputs.darks, inputs.master_dark)} flat={source(inputs.flats, inputs.master_flat)}")
    write_fits(output, result.data, header)
    seconds["save"] = time.perf_counter() - began
    seconds["total"] = time.perf_counter() - started
    report("save", 1, 1, "저장 완료")
    return PipelineResult(
        output=output, masters=masters, frames_used=len(result.used), frames_total=len(result.used) + len(result.failed),
        failed=[(path.name, reason) for path, reason in result.failed], rejected=rejected,
        method=result.method, reference=result.reference, seconds=seconds, shape=tuple(result.data.shape),
    )


def task_master(
    kind: str,
    frames: list[Path],
    settings: PipelineSettings,
    output_dir: str | Path,
    bias_master: Path | None = None,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Combine bias, dark or flat frames into `master_<kind>.fits` (a flat uses `bias_master` if given)."""
    if kind not in KIND_LABELS:
        raise ValueError(f"kind must be one of {tuple(KIND_LABELS)}")
    if not frames:
        raise ValueError(f"{KIND_LABELS[kind]}를 만들 프레임이 없습니다")
    report = _reporter(progress, should_cancel)
    began = time.perf_counter()
    extra = {}
    if kind == "flat" and bias_master:
        extra["bias"] = _load_master(Path(bias_master), KIND_LABELS["bias"])
    master = _build_master(kind, frames, settings, report, **extra)
    output = Path(output_dir) / f"master_{kind}.fits"
    output.parent.mkdir(parents=True, exist_ok=True)
    report(kind, 1, 1, "저장 중")
    write_fits(output, master.data, master.header)
    lines = [f"✔ {KIND_LABELS[kind]}: {len(master.used)}/{count_frames(frames)}장 합성 ({METHOD_LABELS.get(master.method, master.method)})",
             f"  저장: {output}"]
    if master.rejected:
        lines.insert(1, f"  밝기 이상으로 제외: {', '.join(p.name for p in master.rejected)}")
    if extra:
        lines.insert(1, f"  바이어스 제거: {Path(bias_master).name}")
    return StepResult(f"master:{kind}", [output], output, lines, seconds=time.perf_counter() - began)


def task_calibrate(
    lights: list[Path],
    masters: dict[str, Path | None],
    settings: PipelineSettings,
    output_dir: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Write `(light - dark) / flat` (bias only if no dark) for every light into `<output_dir>/calibrated`."""
    if not lights:
        raise ValueError("라이트 프레임이 없습니다")
    chosen = {k: Path(p) for k, p in masters.items() if p}
    if not chosen:
        raise ValueError("마스터 프레임(바이어스·다크·플랫)을 하나 이상 지정하세요")
    report = _reporter(progress, should_cancel)
    began = time.perf_counter()
    arrays = {}
    for kind, path in chosen.items():
        report("calibrate", 0, len(lights), f"{KIND_LABELS[kind]} 불러오는 중")
        arrays[kind] = _load_master(path, KIND_LABELS[kind])
    folder = Path(output_dir) / "calibrated"
    outputs = calibrate_files(
        lights, folder, dark=arrays.get("dark"), bias=arrays.get("bias"), flat=arrays.get("flat"),
        progress=lambda done, total: report("calibrate", done, total, "라이트 보정"),
    )
    used = ", ".join(f"{KIND_LABELS[k]}={p.name}" for k, p in chosen.items())
    lines = [f"✔ 라이트 보정: {len(outputs)}장 저장", f"  사용한 마스터: {used}", f"  저장: {folder}"]
    if "dark" in arrays and "bias" in arrays:
        lines.insert(2, "  (다크가 있어 바이어스는 라이트에 따로 빼지 않습니다: 다크에 바이어스가 들어 있다고 가정)")
    return StepResult("calibrate", outputs, outputs[0], lines, seconds=time.perf_counter() - began)


def task_register(
    frames: list[Path],
    settings: PipelineSettings,
    output_dir: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Align every frame to a reference by its stars and write the results into `<output_dir>/registered`."""
    if count_frames(frames) < 2:  # a SER file counts as all its frames
        raise ValueError("정렬하려면 프레임이 2장 이상 필요합니다")
    report = _reporter(progress, should_cancel)
    labels = {"analyze": "별 검출·정렬 계산", "register": "정렬된 프레임 저장"}
    began = time.perf_counter()
    folder = Path(output_dir) / "registered"
    result = register_files(
        frames, folder, reference=settings.reference, model=settings.model, interpolation=settings.interpolation,
        workers=settings.workers, bayer=settings.bayer,
        progress=lambda stage, done, total: report(stage, done, total, labels[stage]),
    )
    lines = [f"✔ 정렬: {len(result.outputs)}/{len(result.outputs) + len(result.failed)}장 저장 (기준 프레임 #{result.reference + 1})", f"  저장: {folder}"]
    lines += [f"  제외: {path.name} — {reason}" for path, reason in result.failed]
    return StepResult("register", result.outputs, result.reference_output, lines,
                      [(p.name, r) for p, r in result.failed], time.perf_counter() - began)


def task_stack(
    frames: list[Path],
    settings: PipelineSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Stack frames that are already aligned and save the result."""
    if not frames:
        raise ValueError("합성할 프레임이 없습니다")
    report = _reporter(progress, should_cancel)
    labels = {"analyze": "프레임 밝기 측정", "stack": "합성"}
    began = time.perf_counter()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = stack_aligned(
        frames, reference=settings.reference, method=settings.method, sigma_low=settings.sigma_low,
        sigma_high=settings.sigma_high, normalize=settings.normalize, auto_winsorize=settings.auto_winsorize,
        workers=settings.workers, progress=lambda stage, done, total: report(stage, done, total, labels[stage]),
    )
    report("save", 0, 1, "저장 중")
    write_fits(output, result.data, result.header)
    lines = [f"✔ 합성: {len(result.used)}/{len(result.used) + len(result.failed)}장 ({METHOD_LABELS.get(result.method, result.method)})",
             f"  크기 {result.data.shape[-1]}×{result.data.shape[-2]}" + (" (컬러 RGB)" if result.data.ndim == 3 else ""), f"  저장: {output}"]
    lines += [f"  제외: {path.name} — {reason}" for path, reason in result.failed]
    return StepResult("stack", [output], output, lines, [(p.name, r) for p, r in result.failed],
                      time.perf_counter() - began)


def task_background(
    source: str | Path,
    settings: BackgroundSettings,
    output: str | Path,
    save_model: bool = False,
    grid: BackgroundGrid | None = None,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Remove the sky gradient from an image file and save the result (and optionally the removed surface).

    With `grid` (sample points, see `task_background_grid`) the surface is fitted through exactly the points that
    are switched on; without it the points are found automatically.
    """
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("입력과 같은 파일에는 저장할 수 없습니다")
    report = _reporter(progress, should_cancel)
    labels = {"sample": "배경 샘플 측정", "fit": "배경 곡면 계산", "apply": "배경 제거", "save": "저장", "infer": "AI 배경 추정"}
    began = time.perf_counter()
    report("sample", 0, 1, labels["sample"])
    image = read_fits(source)
    stage_report = lambda stage, done, total: report(stage, done, total, labels[stage])  # noqa: E731
    if grid is not None:
        result = extract_from_grid(image.data, grid, settings, progress=stage_report)
    else:
        result = extract_background(image.data, settings, progress=stage_report)
    report("save", 0, 1, labels["save"])
    header = image.header.copy()
    for key in ("BZERO", "BSCALE", "BLANK"):
        header.remove(key, ignore_missing=True)
    header["ASKBGE"] = (f"{settings.model} {settings.correction}", "astrokit background extraction")
    if grid is not None:
        header["HISTORY"] = f"astrokit background grid: {grid.active} of {len(grid)} points used"
    if settings.model == "ai":
        header["HISTORY"] = "astrokit background extraction with a GraXpert AI model (CC BY-NC-SA 4.0)"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_fits(output, result.corrected, header)
    outputs = [output]
    model_path = None
    if save_model:
        model_path = output.with_name(f"{output.stem}_background{output.suffix}")
        write_fits(model_path, result.background, header)
        outputs.append(model_path)
    kind = {"polynomial": "다항식 차수 %d" % settings.order, "rbf": "RBF", "ai": "AI 모델 (GraXpert)"}[settings.model]
    lines = [f"✔ 배경 추출: {kind}, {'빼기' if settings.correction == 'subtract' else '나누기'}"]
    if grid is not None:
        lines.append(f"  편집한 격자 점 {grid.active}/{len(grid)}개로 곡면을 맞췄습니다, 곡면과의 편차 {', '.join(f'{r:.3g}' for r in result.rms)}")
    elif settings.model != "ai":
        lines.append(f"  배경으로 쓴 칸 {result.used}/{result.total}, 곡면과의 편차 {', '.join(f'{r:.3g}' for r in result.rms)}")
    lines += [f"  유지한 하늘 밝기 {', '.join(f'{s:.6g}' for s in result.sky_level)}", f"  저장: {output}"]
    if model_path:
        lines.append(f"  제거한 배경 곡면: {model_path}")
    if grid is None and result.used < 0.5 * result.total:
        lines.append("  ⚠ 절반 넘는 칸이 배경에서 제외되었습니다. 대상이 화면을 많이 차지하면 격자 칸 수를 늘리거나 차수를 낮춰 보세요")
    return StepResult("background", outputs, output, lines, seconds=time.perf_counter() - began)


def task_background_grid(
    source: str | Path,
    settings: BackgroundSettings,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Step 1 of the background extraction: find the sample points of an image (`StepResult.data` is the grid).

    Nothing is written; the user looks at the points in the viewer, edits them, and `task_background` with the grid
    does the correction.
    """
    source = Path(source)
    report = _reporter(progress, should_cancel)
    labels = {"sample": "배경 샘플 측정", "fit": "배경 판정"}
    began = time.perf_counter()
    report("sample", 0, 1, labels["sample"])
    image = read_fits(source)
    grid = compute_grid(image.data, settings, progress=lambda stage, done, total: report(stage, done, total, labels[stage]))
    lines = [f"✔ 격자 계산: 점 {len(grid)}개 중 {grid.active}개가 배경으로 켜졌습니다",
             f"  측정 상자 {grid.box}픽셀. 이미지에서 점을 추가·이동·삭제하거나 더블클릭으로 켜고 끈 뒤 '배경 보정'을 누르세요"]
    if grid.active < 0.5 * len(grid):
        lines.append("  ⚠ 절반 넘는 점이 꺼졌습니다. 대상이 화면을 많이 차지하면 격자 칸 수를 늘리거나 제외 강도를 올려 보세요")
    return StepResult("background_grid", [], source, lines, seconds=time.perf_counter() - began, data=grid)


def task_denoise(
    source: str | Path,
    settings: DenoiseSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Reduce the noise of an image file (AI model or wavelet filter) and save the result."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("입력과 같은 파일에는 저장할 수 없습니다")
    report = _reporter(progress, should_cancel)
    labels = {"denoise": "노이즈 제거", "save": "저장"}
    began = time.perf_counter()
    report("denoise", 0, 1, labels["denoise"])
    image = read_fits(source)
    try:
        result = denoise_image(image.data, settings, progress=lambda stage, done, total: report(stage, done, total, labels[stage]),
                               should_cancel=should_cancel)
    except InterruptedError:
        raise Cancelled() from None
    report("save", 0, 1, labels["save"])
    header = image.header.copy()
    for key in ("BZERO", "BSCALE", "BLANK"):
        header.remove(key, ignore_missing=True)
    method = "GraXpert AI model (CC BY-NC-SA 4.0)" if settings.method == "ai" else "wavelet"
    header["ASKDN"] = (f"{settings.method} {settings.strength:.2f}", "astrokit noise reduction")
    header["HISTORY"] = f"astrokit noise reduction: {method}, strength {settings.strength:.2f}"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_fits(output, result.corrected, header)
    name = "AI 모델 (GraXpert)" if settings.method == "ai" else "웨이블릿"
    lines = [f"✔ 노이즈 제거: {name}, 적용 강도 {round(settings.strength * 100)}%",
             "  이웃 픽셀 차이로 잰 잡음 (채널별): "
             + ", ".join(f"{b:.4g} → {a:.4g}" for b, a in zip(result.noise_before, result.noise_after)),
             f"  저장: {output}"]
    return StepResult("denoise", [output], output, lines, seconds=time.perf_counter() - began)


def task_colour(
    source: str | Path,
    settings: ColourSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Neutralize the sky and/or white-balance a linear RGB image file and save the result."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("입력과 같은 파일에는 저장할 수 없습니다")
    report = _reporter(progress, should_cancel)
    labels = {"sky": "하늘 밝기 측정", "stars": "별 색 측정", "apply": "색 보정", "save": "저장"}
    began = time.perf_counter()
    report("sky", 0, 1, labels["sky"])
    image = read_fits(source)
    if image.data.ndim != 3 or image.data.shape[0] != 3:
        raise ValueError(f"{source.name}은(는) 컬러(RGB 3채널) 이미지가 아닙니다. 컬러 카메라 원본을 합성한 결과에 쓰세요")
    result = balance_colour(image.data, settings, progress=lambda stage, done, total: report(stage, done, total, labels[stage]))
    report("save", 0, 1, labels["save"])
    header = image.header.copy()
    for key in ("BZERO", "BSCALE", "BLANK"):
        header.remove(key, ignore_missing=True)
    steps = " + ".join(name for name, on in (("neutralize", settings.neutralize), ("white balance", settings.white_balance)) if on)
    header["HISTORY"] = f"astrokit colour balance: {steps}; gains R,G,B = " + ", ".join(f"{g:.4f}" for g in result.gains)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_fits(output, result.corrected, header)
    lines = [f"✔ 컬러 보정: {'하늘 중립화' if settings.neutralize else ''}{' + ' if settings.neutralize and settings.white_balance else ''}"
             f"{'화이트밸런스' if settings.white_balance else ''}",
             f"  보정 전 하늘 밝기 R,G,B = {', '.join(f'{s:.6g}' for s in result.sky)}"]
    if settings.white_balance:
        lines.append(f"  별 {result.stars}개 기준 배율 R,G,B = {', '.join(f'{g:.3f}' for g in result.gains)} (평균적인 별이 흰색이 되도록)")
    lines.append(f"  저장: {output}")
    return StepResult("colour", [output], output, lines, seconds=time.perf_counter() - began)


def task_solar(
    frames: list[Path],
    settings: SolarSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Align the frames of a solar video (or FITS frames) by the Sun and average them into one image."""
    report = _reporter(progress, should_cancel)
    labels = {"align": "프레임 정렬", "local": "구역별 흔들림 측정·보정", "stack": "합성"}
    began = time.perf_counter()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = stack_solar(frames, settings, progress=lambda stage, done, total: report(stage, done, total, labels[stage]))
    report("save", 0, 1, "저장 중")
    write_fits(output, result.data, result.header)
    total = len(result.used) + len(result.failed)
    mode = {"disc": "전체 원반 (원반 중심 맞춤)", "surface": "부분 원반·확대 (표면 무늬 맞춤)"}[result.mode]
    lines = [f"✔ 태양 합성: {len(result.used)}/{total}장, {mode}" + (" — 자동 판별" if settings.mode == "auto" else ""),
             f"  크기 {result.data.shape[-1]}×{result.data.shape[-2]}" + (" (컬러 RGB)" if result.data.ndim == 3 else "")]
    shifts = np.array(result.shifts)
    if len(shifts):
        spread = np.sqrt(((shifts - np.median(shifts, axis=0)) ** 2).mean(axis=0))
        lines.append(f"  프레임마다 움직인 정도: 가로 {shifts[:, 0].min():.1f}~{shifts[:, 0].max():.1f}, 세로 {shifts[:, 1].min():.1f}~{shifts[:, 1].max():.1f}픽셀 "
                     f"(표준편차 {spread[0]:.2f}, {spread[1]:.2f})")
    if result.discs:
        lines.append(f"  원반 반지름 {np.mean([d.radius for d in result.discs]):.1f}픽셀, 가장자리 점의 편차 {np.mean([d.spread for d in result.discs]):.2f}픽셀")
    if result.local:
        info = result.local
        lines.append(f"  다중 지점 정렬: 구역 {info['squares']:,}개(한 변 {info['size']}픽셀) 중 {100 * info['trusted']:.0f}%에서 이동량을 믿을 수 있었고, "
                     f"평균 {info['mean_shift']:.1f}픽셀·최대 {info['max_shift']:.1f}픽셀 보정했습니다")
        if info["keep"] < 100:
            lines.append(f"  구역마다 가장 선명한 프레임 {info['keep']}%만 사용했습니다")
        if info["trusted"] < 0.25:
            lines.append("  ⚠ 믿을 수 있는 구역이 적습니다. 화면에 무늬(흑점·림·필라멘트)가 적거나 대비가 낮아서 보정 효과가 작을 수 있습니다")
    if result.mode == "surface" and result.keyframes > 1:
        lines.append(f"  화면이 많이 움직여 기준 프레임을 {result.keyframes}번 바꿔 가며 맞췄습니다")
    lines.append(f"  저장: {output}")
    lines += [f"  제외: {path.name} — {reason}" for path, reason in result.failed[:30]]
    if len(result.failed) > 30:
        lines.append(f"  … 외 {len(result.failed) - 30}장 제외")
    return StepResult("solar", [output], output, lines, [(p.name, r) for p, r in result.failed], time.perf_counter() - began)


def task_sharpen(
    source: str | Path,
    settings: SharpenSettings,
    output: str | Path,
    *,
    progress: Progress | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StepResult:
    """Sharpen an image file by Richardson-Lucy deconvolution and save the result."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("입력과 같은 파일에는 저장할 수 없습니다")
    report = _reporter(progress, should_cancel)
    began = time.perf_counter()
    report("sharpen", 0, 1, "선명화")
    image = read_fits(source)
    planes = 1 if image.data.ndim == 2 else image.data.shape[0]
    result = sharpen_image(image.data, settings,
                           progress=lambda plane, done, total: report("sharpen", plane * total + done, planes * total, "선명화"))
    report("save", 0, 1, "저장")
    header = image.header.copy()
    for key in ("BZERO", "BSCALE", "BLANK"):
        header.remove(key, ignore_missing=True)
    header["ASKSHARP"] = (f"RL sigma={settings.sigma:g} it={settings.iterations}", "astrokit sharpening")
    header["HISTORY"] = (f"astrokit sharpening: Richardson-Lucy, PSF sigma {settings.sigma:g}px, {settings.iterations} iterations, "
                         f"damping {settings.damping:g}, strength {settings.strength:g}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_fits(output, result.corrected, header)
    lines = [f"✔ 선명화: 리처드슨-루시 디컨볼루션, 번짐 폭(σ) {settings.sigma:g}픽셀, {settings.iterations}회, 적용 강도 {round(settings.strength * 100)}%",
             "  잡음 수준 (채널별): " + ", ".join(f"{n:.4g}" for n in result.noise), f"  저장: {output}"]
    return StepResult("sharpen", [output], output, lines, seconds=time.perf_counter() - began)


TASKS = {
    "pipeline": run_pipeline,
    "master": task_master,
    "calibrate": task_calibrate,
    "register": task_register,
    "stack": task_stack,
    "background": task_background,
    "background_grid": task_background_grid,
    "colour": task_colour,
    "denoise": task_denoise,
    "solar": task_solar,
    "sharpen": task_sharpen,
}
