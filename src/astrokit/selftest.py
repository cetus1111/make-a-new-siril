"""A quick check that a packaged program (or any installation) has everything it needs.

`Astrokit.exe --selftest result.txt` runs it and writes what it did into `result.txt` (a windowed program has no
console). The exit code is 0 when every step worked. It checks the libraries, the compiled kernels, the worker process
(the part of a frozen program that most often breaks), the solar stacking and the window itself.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _stars(shape, rng, n=60):
    import numpy as np

    h, w = shape
    xy = np.column_stack([rng.uniform(30, w - 30, n), rng.uniform(30, h - 30, n)])
    flux = np.exp(rng.uniform(np.log(3000), np.log(30000), n))
    return xy, flux


def _render(xy, flux, shape, rng, shift=(0.0, 0.0), noise=8.0):
    import numpy as np

    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    image = np.full(shape, 200.0, np.float32)
    for (x, y), f in zip(xy, flux):
        x, y = x + shift[0], y + shift[1]
        if 3 < x < w - 3 and 3 < y < h - 3:
            x0, x1, y0, y1 = int(x) - 8, int(x) + 9, int(y) - 8, int(y) + 9
            sub = (slice(max(y0, 0), min(y1, h)), slice(max(x0, 0), min(x1, w)))
            image[sub] += f / (2 * np.pi * 1.6 ** 2) * np.exp(-((xx[sub] - x) ** 2 + (yy[sub] - y) ** 2) / (2 * 1.6 ** 2))
    return image + rng.normal(0, noise, shape).astype(np.float32)


def run(log) -> bool:
    """Run every check; `log(text)` gets one line per step. Returns True if all worked."""
    ok = True

    def step(name, fn):
        nonlocal ok
        began = time.perf_counter()
        try:
            detail = fn()
            log(f"OK    {name} ({time.perf_counter() - began:.1f} s){' - ' + str(detail) if detail else ''}")
        except BaseException as error:  # a failed step must not stop the others
            ok = False
            log(f"FAIL  {name}: {type(error).__name__}: {error}")
            log(traceback.format_exc())

    import numpy as np

    rng = np.random.default_rng(1)
    folder = Path(tempfile.mkdtemp(prefix="astrokit_selftest_"))

    def libraries():
        import astroalign  # noqa: F401
        import astropy
        import cv2
        import numba
        import pyqtgraph  # noqa: F401
        import scipy
        import sep  # noqa: F401
        import skimage  # noqa: F401

        try:
            import onnxruntime

            ai = f"onnxruntime {onnxruntime.__version__}"
        except ImportError:
            ai = "no onnxruntime (the AI models cannot be used)"
        return f"numpy {np.__version__}, scipy {scipy.__version__}, astropy {astropy.__version__}, cv2 {cv2.__version__}, numba {numba.__version__}; {ai}"

    def stacking():
        from astrokit.io import read_fits, write_fits
        from astrokit.stacking import stack_lights

        shape = (260, 360)
        xy, flux = _stars(shape, rng)
        paths = []
        for i in range(12):
            path = folder / f"light_{i:02d}.fits"
            write_fits(path, np.rint(_render(xy, flux, shape, rng, rng.uniform(-6, 6, 2))).clip(0, 65535).astype(np.uint16))
            paths.append(path)
        result = stack_lights(paths, workers=2)  # numba kernels, star detection, matching, warping
        if len(result.used) != 12 or result.data.shape != shape:
            raise RuntimeError(f"stacked {len(result.used)} of 12 frames, shape {result.data.shape}")
        write_fits(folder / "stack.fits", result.data, result.header)
        return f"{len(result.used)} frames, {read_fits(folder / 'stack.fits').data.shape}"

    def solar_in_a_worker():
        import cv2

        from astrokit.io import SerColor, write_ser
        from astrokit.jobs import TaskJob
        from astrokit.solar import SolarSettings

        h, w = 180, 240
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        frames = []
        for _ in range(6):
            cx, cy = 120 + rng.uniform(-4, 4), 90 + rng.uniform(-4, 4)
            rho = np.hypot(xx - cx, yy - cy) / 70
            disc = 200 * np.clip(1 - rho ** 2, 0, None) ** 0.35 / (1 + np.exp(np.clip((rho - 1) * 70 / 1.2, -50, 50)))
            frames.append(np.clip(cv2.GaussianBlur(disc, (0, 0), 1.0) + rng.normal(0, 3, (h, w)) + 3, 0, 255).astype(np.uint8))
        video = folder / "sun.ser"
        write_ser(video, frames, color_id=SerColor.MONO)
        output = folder / "solar.fits"
        job = TaskJob("solar", ([video], SolarSettings(mode="auto"), output))  # a separate worker process
        job.start()
        deadline = time.monotonic() + 180
        lines = []
        while time.monotonic() < deadline:
            for event in job.poll():
                if event[0] == "done":
                    lines = event[1].lines
                    deadline = 0
                elif event[0] in ("error", "cancelled"):
                    raise RuntimeError(str(event[1:]))
            time.sleep(0.1)
        if not output.exists():
            raise RuntimeError("the worker did not finish in time")
        return lines[0] if lines else ""

    def sharpening():
        from astrokit.sharpen import SharpenSettings, sharpen_image

        image = rng.normal(100, 5, (80, 100)).astype(np.float32)
        return f"{sharpen_image(image, SharpenSettings(sigma=2.0, iterations=5)).corrected.shape}"

    def window():
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("ASTROKIT_DATA_DIR", str(folder / "data"))
        from PySide6.QtWidgets import QApplication

        from astrokit.gui.app import app_icon, apply_dark_theme
        from astrokit.gui.viewer import ViewerWindow

        app = QApplication.instance() or QApplication([])
        apply_dark_theme(app)
        view = ViewerWindow()
        view.show()
        if not view.open_path(folder / "stack.fits"):
            raise RuntimeError("the stack could not be shown")
        view.grab()
        icon = "icon found" if not app_icon().isNull() else "NO ICON"
        view.close()
        return icon

    step("libraries", libraries)
    step("stack of 12 frames (numba, star matching)", stacking)
    step("solar stack in a worker process", solar_in_a_worker)
    step("sharpening", sharpening)
    step("window and viewer", window)
    return ok


def main(argv: list[str]) -> int:
    """`--selftest [result.txt]`: run the checks, write the report to the file (or print it), return 0 if all worked."""
    target = Path(argv[argv.index("--selftest") + 1]) if "--selftest" in argv and len(argv) > argv.index("--selftest") + 1 else None
    lines: list[str] = []

    def log(text: str) -> None:
        lines.append(text)
        if target is None:
            print(text, flush=True)

    log(f"astrokit selftest, python {sys.version.split()[0]}{' (packaged)' if getattr(sys, 'frozen', False) else ''}")
    ok = run(log)
    log("ALL OK" if ok else "SOME STEPS FAILED")
    if target is not None:
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1
