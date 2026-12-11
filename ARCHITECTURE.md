# Astrokit: structure of the program

Astrokit is a Windows desktop program for astrophotography processing (FITS and SER input, CPU only, Korean user
interface, dark theme). It is written in Python 3.12 with PySide6 for the window. About 10,700 lines of source and 44 test
files. This page explains how the pieces fit together so that the code can be read in a sensible order.

## 1. Two layers that never mix

```
src/astrokit/            processing code: NO Qt anywhere, usable from scripts and tests
src/astrokit/io/         reading and writing files (FITS, SER)
src/astrokit/gui/        the window: PySide6, calls the processing code through jobs
```

`display.py` and `export.py` also contain no Qt although they serve the window. Everything the window does to an
image is an ordinary function that takes arrays and returns arrays.

## 2. Processing modules (`src/astrokit/`)

| Module | What it does |
|---|---|
| `io/fits_io.py` | `read_fits` / `write_fits` on top of astropy. Colour cubes are (C, H, W). |
| `io/ser_io.py` | SER video reader (memory-mapped, byte order detected from the pixel data) and writer. |
| `io/sources.py` | **SER frames as FITS-like frames.** A frame is the path `video.ser\|12` (`\|` cannot be in a Windows file name). `expand_frames`, `read_header` (a made-up FITS header), `frame_name`. `read_fits` understands these paths. |
| `calibration.py` | Master bias/dark/flat, outlier-clipping kernels (numba), `_FrameReader` (row-range reads of one FITS file or one SER frame). |
| `debayer.py` | Malvar-He-Cutler demosaicing for colour-camera mosaics. |
| `registration.py` | Star detection (sep), triangle matching (astroalign) and transform fitting, warping. |
| `stacking.py` | The stacking engine: `stack_lights` (everything in two passes, bounded memory), `register_files`, `stack_aligned`. |
| `background.py`, `ai_background.py` | Sky-gradient removal: polynomial / RBF surface fitted through sample points, or a GraXpert AI model (ONNX). |
| `denoise.py`, `ai_denoise.py` | Noise reduction: wavelet filter or the GraXpert denoise model (tiles of 256 pixels). |
| `sharpen.py` | Richardson-Lucy deconvolution with a Gaussian PSF. |
| `colour.py` | Colour balance of a linear RGB stack (sky neutralization, star-based white balance). |
| `solar.py` | **Solar stacking**: align frames by the disc centre (full disc) or by phase correlation of the surface (partial disc), then average. |
| `solar_local.py` | Multi-point alignment against atmospheric turbulence (many small squares, smooth shift field, sharpest frames per square). |
| `export.py` | Save the picture as FITS / PNG / TIFF / JPEG in 8, 16 and 32 bits. |
| `pipeline.py` | **The task layer.** One function per step (`task_master`, `task_calibrate`, `task_register`, `task_stack`, `task_background`, `task_denoise`, `task_sharpen`, `task_colour`, `task_solar`) plus `run_pipeline`; all registered in `TASKS`. Each takes `progress(...)` and `should_cancel()`. |
| `jobs.py` | Runs a task in a separate worker process (spawn) and sends progress events back. `TaskJob("name", args)`. |
| `settings.py` | Per-user settings, the last session (tabs), default output folders. |
| `selftest.py` | `Astrokit.exe --selftest report.txt`: checks that an installation or a packaged exe works. |

### How data flows

```
files (FITS / SER)
  -> io (frames)          -> calibration (masters, light calibration)
  -> registration         -> stacking             -> a stack (FITS)
  -> background -> denoise -> sharpen -> colour   (each reads and writes a FITS file)

solar videos: io/sources -> solar (+ solar_local) -> a stack (FITS)
```

Every step after the stack works on a **finished FITS file** and writes a new one (`*_bkg.fits`, `*_dn.fits`,
`*_sharp.fits`, `*_color.fits`). The window keeps those files in the image library of the tab.

## 3. The window (`src/astrokit/gui/`)

- `app.py`: entry point (`astrokit-viewer`), dark theme, `multiprocessing.freeze_support()`.
- `viewer.py`: `ViewerWindow`. Image display, stretch, histogram, FITS header, docks, menus, work tabs, session save.
- `canvas.py`, `display.py`: painting of huge images (preview pyramid), stretches (auto / linear / asinh).
- **One panel per step**, each a `QWidget` with `running`, `set_blocked`, `cancel`, `shutdown` and signals
  `resultReady` / `runningChanged`: `pipeline_panel.py` (calibrate/register/stack), `solar_panel.py`,
  `background_panel.py`, `denoise_panel.py`, `sharpen_panel.py`, `colour_panel.py`.
- `batch.py`: `BatchMixin`, runs the same task on every selected library image one after another.
- `library_panel.py`: the image library (multi-select, drag to a new tab, right-click save).
- `work_tabs.py`, `viewer.py`: **work tabs.** Every tab has its own panels, library and view; tabs are saved between
  sessions. Only one job runs at a time in the whole window (`ViewerWindow._on_job_running`).
- `export_dialog.py`: "save in another format" dialog.

Panels never compute anything themselves: they build a `TaskJob("task name", args)`, poll its events with a timer and
show progress. The task itself runs in `pipeline.py` inside the worker process.

## 4. Conventions worth knowing

- Images are `(H, W)` or `(3, H, W)` arrays (FITS order). Frames read from SER keep their top-down row order and the
  header says `ROWORDER = TOP-DOWN`; the viewer flips FITS images unless told so.
- Pixels with no data are NaN; the clipping kernels skip NaN.
- Heavy loops are numba (`@njit`) or OpenCV/SciPy calls that release the GIL; memory is bounded by reading strips.
- Output file names are derived from the source (`stack.fits` -> `stack_bkg.fits` ...); overwriting is always asked.
- Korean (non-ASCII) paths must work everywhere: OpenCV file functions are avoided (images are encoded in memory and
  written with `Path.write_bytes`).
- The GraXpert AI models are **not part of the project** (licence CC BY-NC-SA 4.0). The program looks for them in
  GraXpert's folder or in a path the user gives.

## 5. Running, testing, packaging

```
pip install -e ".[dev,ai]"
astrokit-viewer                       # or: python -m astrokit.gui
python -m pytest -q                   # about 650 tests, GUI tests run offscreen
packaging\build_exe.ps1               # builds dist\Astrokit\Astrokit.exe with PyInstaller and runs its selftest
```

Tests live in `tests/` (`test_<module>.py`); `tests/synthetic.py` and the helpers in `test_stacking.py` build small
synthetic star fields; `tests/conftest.py` stops the GUI tests from starting real worker processes and gives every test
its own settings folder.

## 6. Suggested reading order

1. `pipeline.py` (what the program can do, one function per step)
2. `stacking.py` and `registration.py` (the core)
3. `io/sources.py` and `solar.py` (SER and the solar path)
4. `gui/viewer.py`, then one panel (`gui/colour_panel.py` is the smallest) and `gui/batch.py`
5. `jobs.py` (how a task runs in another process)
