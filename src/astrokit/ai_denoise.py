"""AI noise reduction with a GraXpert denoising model (an ONNX file).

Like the background model (see `astrokit.ai_background`) the file is not part of this program: it is what the user
downloaded with GraXpert (CC BY-NC-SA 4.0, GraXpert Development Team) and is read from GraXpert's own model folder or
from a path the user gives. It runs on the CPU through onnxruntime.

The model takes pictures of exactly 256 x 256 pixels with three channels and gives back the same picture with the
noise taken out. A whole image is therefore processed in overlapping tiles:

1. Every channel is scaled to the units the model works in: the sky level is subtracted and the result divided by
   20 times the noise (the noise is measured from differences between neighbouring pixels, so gradients, stars and
   nebulae do not count). On a synthetic star field with a known clean version this scaling left 10-11 % of the
   original noise at every noise level tried (30 to 700 ADU); scalings that fix the units without regard to the
   noise, such as dividing by the brightest pixel, left 45 % or worse.
2. The image is cut into 256 x 256 tiles that overlap by 32 pixels (64 for a more careful run); each
   tile is denoised and the tiles are joined with weights that fade towards their edges, so no seams show.
3. The result is scaled back, and `strength` blends it with the original (1 = fully denoised).

A colour image goes in as its three channels at once (each scaled on its own); a mono image is copied into all three.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

TILE = 256
OVERLAP = 32  # a join is invisible already at 16 (tested); 32 leaves some margin and saves tiles on large images
UNIT = 20.0  # the noise is scaled to 1/UNIT of the model's unit range
BATCH = 4
_sessions: dict[str, object] = {}
_lock = threading.Lock()


class AIUnavailable(RuntimeError):
    """The AI noise reduction cannot run (no onnxruntime, no model file, or a model that does not fit)."""


def graxpert_model_folders() -> list[Path]:
    """Places where GraXpert keeps its denoising models (the newest version is tried first)."""
    bases = []
    for variable in ("LOCALAPPDATA", "APPDATA"):
        if os.environ.get(variable):
            bases.append(Path(os.environ[variable]) / "GraXpert" / "GraXpert" / "denoise-ai-models")
    bases.append(Path.home() / ".local" / "share" / "GraXpert" / "denoise-ai-models")
    return bases


def find_model(configured: str | Path | None = None) -> Path | None:
    """The model file to use: `configured` if it exists, else the newest one in GraXpert's folder."""
    if configured and str(configured).strip():
        path = Path(configured)
        return path if path.is_file() else None
    found: list[tuple[tuple, Path]] = []
    for base in graxpert_model_folders():
        if base.is_dir():
            for model in base.glob("*/model.onnx"):
                version = tuple(int(p) if p.isdigit() else 0 for p in model.parent.name.split("."))
                found.append((version, model))
    return max(found)[1] if found else None


def runtime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _session(path: Path):
    key = str(path.resolve())
    with _lock:
        if key not in _sessions:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise AIUnavailable("onnxruntime이 설치되어 있지 않습니다 (pip install onnxruntime)") from error
            options = ort.SessionOptions()
            options.log_severity_level = 3
            try:
                session = ort.InferenceSession(key, sess_options=options, providers=["CPUExecutionProvider"])
            except Exception as error:  # a file that is not a model, a damaged download, ...
                raise AIUnavailable(f"모델 파일을 열 수 없습니다: {path.name} ({error})") from error
            shape = session.get_inputs()[0].shape
            if len(shape) != 4 or shape[1:] != [TILE, TILE, 3]:
                raise AIUnavailable(f"노이즈 제거 모델이 아닌 것 같습니다 (입력 모양 {shape}, 필요: [N, {TILE}, {TILE}, 3])")
            _sessions[key] = session
        return _sessions[key]


def estimate_noise(plane: np.ndarray) -> float:
    """The noise of an image from the differences between neighbouring pixels (robust against structure)."""
    finite = np.isfinite(plane)
    horizontal = (plane[:, 1:] - plane[:, :-1])[::2, ::2]
    vertical = (plane[1:, :] - plane[:-1, :])[::2, ::2]
    values = np.concatenate([horizontal[np.isfinite(horizontal)], vertical[np.isfinite(vertical)]])
    if values.size == 0 or not finite.any():
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))) / np.sqrt(2.0))


def _weights(size: int, overlap: int) -> np.ndarray:
    """A tile's blending weights: 1 inside, a smooth ramp over the overlap at its edges."""
    ramp = np.ones(size, np.float32)
    n = overlap
    fade = (np.sin(np.linspace(0, np.pi / 2, n, endpoint=False)) ** 2).astype(np.float32) + 1e-3
    ramp[:n] = fade
    ramp[-n:] = fade[::-1]
    return np.outer(ramp, ramp)


def _positions(length: int, overlap: int = OVERLAP) -> list[int]:
    """Tile starts along one side: stride TILE - overlap, the last tile pushed back so it ends at the edge."""
    stride = TILE - overlap
    if length <= TILE:
        return [0]
    starts = list(range(0, length - TILE + 1, stride))
    if starts[-1] != length - TILE:
        starts.append(length - TILE)
    return starts


def tile_count(height: int, width: int, overlap: int = OVERLAP) -> int:
    return len(_positions(max(height, TILE), overlap)) * len(_positions(max(width, TILE), overlap))


def denoise(
    image: np.ndarray,
    model_path: str | Path | None = None,
    strength: float = 1.0,
    progress: Callable[[str, int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    overlap: int = OVERLAP,
) -> np.ndarray:
    """Remove the noise from a mono (H, W) or colour (3, H, W) image; returns float32 of the same shape.

    progress("denoise", tiles_done, tiles_total) is called after every batch of tiles. should_cancel, when it
    returns True, stops the work by raising `InterruptedError`.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    if not 8 <= overlap <= TILE // 2:
        raise ValueError(f"overlap must be between 8 and {TILE // 2} pixels")
    data = np.asarray(image, dtype=np.float32)
    if data.ndim not in (2, 3):
        raise ValueError("image must be 2D (H, W) or 3D (channels, H, W)")
    planes = data[None] if data.ndim == 2 else data
    path = find_model(model_path)
    if path is None:
        raise AIUnavailable("노이즈 제거 AI 모델 파일을 찾지 못했습니다. GraXpert에서 받은 model.onnx의 위치를 지정하세요")
    session = _session(path)
    report = progress or (lambda *_: None)
    name_in, name_out = session.get_inputs()[0].name, session.get_outputs()[0].name

    height, width = planes.shape[1:]
    pad_y, pad_x = max(0, TILE - height), max(0, TILE - width)
    groups = [list(range(3))] if len(planes) == 3 else [[i] for i in range(len(planes))]
    out = np.empty_like(planes)
    total = len(groups) * tile_count(height, width, overlap)
    done = 0
    weights = _weights(TILE, overlap)[..., None]
    for group in groups:
        scaled, restore = [], []
        for i in group:
            plane = planes[i]
            median = float(np.nanmedian(plane)) if np.isfinite(plane).any() else 0.0
            noise = estimate_noise(plane) or float(np.nanstd(plane)) or 1.0
            scale = UNIT * noise
            clean = np.where(np.isfinite(plane), plane, np.float32(median))
            scaled.append(((clean - median) / scale).astype(np.float32))
            restore.append((median, scale))
        stack = np.stack(scaled * (3 if len(group) == 1 else 1), axis=-1)  # (H, W, 3)
        if pad_y or pad_x:
            stack = np.pad(stack, ((0, pad_y), (0, pad_x), (0, 0)), mode="reflect")
        accum = np.zeros(stack.shape, np.float32)
        weight_sum = np.zeros(stack.shape[:2] + (1,), np.float32)
        origins = [(y, x) for y in _positions(stack.shape[0], overlap) for x in _positions(stack.shape[1], overlap)]
        for start in range(0, len(origins), BATCH):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            chunk = origins[start:start + BATCH]
            batch = np.stack([stack[y:y + TILE, x:x + TILE] for y, x in chunk]).astype(np.float32)
            answer = session.run([name_out], {name_in: batch})[0]
            if answer.shape != batch.shape or not np.isfinite(answer).all():
                raise AIUnavailable("모델이 올바르지 않은 값을 돌려주었습니다")
            for (y, x), tile in zip(chunk, answer):
                accum[y:y + TILE, x:x + TILE] += tile * weights
                weight_sum[y:y + TILE, x:x + TILE] += weights
            done += len(chunk)
            report("denoise", done, total)
        result = (accum / weight_sum)[:height, :width]
        for slot, i in enumerate(group):
            median, scale = restore[i - group[0]]
            channel = result[..., slot if len(group) > 1 else 0] * scale + median
            if strength < 1.0:
                channel = strength * channel + (1.0 - strength) * planes[i]
            out[i] = np.where(np.isfinite(planes[i]), channel, np.nan)
    return out[0] if data.ndim == 2 else out
