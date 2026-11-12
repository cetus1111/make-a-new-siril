"""AI background estimation with a GraXpert background-extraction model (an ONNX file).

The model is not part of this program and is not copied: it is a file the user downloaded with GraXpert
(licensed CC BY-NC-SA 4.0 by the GraXpert team), found in GraXpert's own model folder or chosen by hand.
It runs on the CPU through onnxruntime.

What the model takes and gives is a 256 x 256 x 3 picture: it looks at a small version of the whole image
and answers with a small picture of the sky background underneath it. Here that works as follows:

1. The image is shrunk to 256 x 256 (area averaging, so stars melt into the sky) and stretched the way
   an astrophotographer would look at it: black point at the sky minus 2.8 sigma, white point at the
   99.9th percentile, and a midtone curve that puts the median sky at 25 % brightness. The model sees
   a faint gradient clearly only in such a stretched picture. (Several scalings were tried against a
   known gradient added to a real image; this one returned it with the smallest error, 3 %.)
2. The answer is taken back through the inverse of that stretch, which turns it into a background level in
   the image's own units, and enlarged to the full size with a smooth cubic interpolation.

A colour image goes in as its three channels, each stretched on its own. A mono image is copied into all
three. The result is a smooth surface per channel, to be subtracted or divided out like the surfaces of
`astrokit.background`.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

SIZE = 256
TARGET_SKY = 0.25  # the median sky of the stretched picture
SHADOW_SIGMAS = 2.8
_sessions: dict[str, object] = {}
_lock = threading.Lock()


class AIUnavailable(RuntimeError):
    """The AI background cannot run (no onnxruntime, no model file, or a model that does not fit)."""


def graxpert_model_folders() -> list[Path]:
    """Places where GraXpert keeps its background models (the newest version is tried first)."""
    bases = []
    for variable in ("LOCALAPPDATA", "APPDATA"):
        if os.environ.get(variable):
            bases.append(Path(os.environ[variable]) / "GraXpert" / "GraXpert" / "bge-ai-models")
    bases.append(Path.home() / ".local" / "share" / "GraXpert" / "bge-ai-models")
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
            if len(shape) != 4 or shape[1:] != [SIZE, SIZE, 3]:
                raise AIUnavailable(f"배경 추출 모델이 아닌 것 같습니다 (입력 모양 {shape}, 필요: [N, {SIZE}, {SIZE}, 3])")
            _sessions[key] = session
        return _sessions[key]


def _stretch(small: np.ndarray):
    """The stretched copy of a 256 x 256 channel and the function that undoes the stretch."""
    median = float(np.median(small))
    mad = 1.4826 * float(np.median(np.abs(small - median)))
    if mad <= 1e-12 * max(1.0, abs(median)):
        mad = float(small.std()) or 1.0
    black = median - SHADOW_SIGMAS * mad
    white = float(np.percentile(small, 99.9))
    if white <= black:
        white = black + mad
    scaled = np.clip((small - black) / (white - black), 0.0, 1.0)
    mid0 = float(np.clip((median - black) / (white - black), 1e-4, 0.99))
    m = (TARGET_SKY - 1.0) * mid0 / ((2.0 * TARGET_SKY - 1.0) * mid0 - TARGET_SKY)  # median -> TARGET_SKY

    def forward(x):
        return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)

    def inverse(y):
        y = np.clip(y, 1e-5, 1.0 - 1e-5)
        return (m * y) / ((2.0 * m - 1.0) * y - (m - 1.0)) * (white - black) + black

    return forward(scaled).astype(np.float32), inverse


def ai_surfaces(
    planes: np.ndarray,
    model_path: str | Path | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> np.ndarray:
    """The background surface of each plane of `planes` (C, H, W) or (H, W), as float32 in the same shape."""
    data = np.asarray(planes, dtype=np.float32)
    if data.ndim not in (2, 3):
        raise ValueError("image must be 2D (H, W) or 3D (channels, H, W)")
    stack = data[None] if data.ndim == 2 else data
    path = find_model(model_path)
    if path is None:
        raise AIUnavailable("배경 추출 AI 모델 파일을 찾지 못했습니다. GraXpert에서 받은 model.onnx의 위치를 지정하세요")
    report = progress or (lambda *_: None)
    report("infer", 0, 2)
    session = _session(path)
    report("infer", 1, 2)

    height, width = stack.shape[1:]
    smalls, inverses = [], []
    for plane in stack:
        clean = np.where(np.isfinite(plane), plane, np.float32(np.nanmedian(plane) if np.isfinite(plane).any() else 0.0))
        small = cv2.resize(clean, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        stretched, inverse = _stretch(small)
        smalls.append(stretched)
        inverses.append(inverse)

    # three channels travel together; anything else is run channel by channel, copied into all three
    groups = [list(range(3))] if len(stack) == 3 else [[i] for i in range(len(stack))]
    surfaces = [None] * len(stack)
    name_in, name_out = session.get_inputs()[0].name, session.get_outputs()[0].name
    for group in groups:
        batch = np.stack([smalls[i] for i in group] * (3 if len(group) == 1 else 1), axis=-1)[None].astype(np.float32)
        answer = session.run([name_out], {name_in: batch})[0][0]
        if not np.isfinite(answer).all():
            raise AIUnavailable("모델이 올바르지 않은 값을 돌려주었습니다")
        for slot, i in enumerate(group):
            small_background = inverses[i](answer[..., slot if len(group) > 1 else 0])
            surfaces[i] = cv2.resize(small_background.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    report("infer", 2, 2)
    out = np.stack(surfaces)
    return out[0] if data.ndim == 2 else out
