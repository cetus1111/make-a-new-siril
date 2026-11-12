"""Folders and files with Korean (or any other non-ASCII) names must work in every part of the program.

Siril cannot open files from such folders on Windows. These tests run the real code paths (FITS and SER
files, calibration, stacking, the worker process that runs a job, the saved library and settings) inside
folders named in Korean, Japanese, with an emoji and with spaces and brackets.
"""

import time

import numpy as np
import pytest
from synthetic import make_dataset
from test_colour import make_colour_frames
from test_stacking import SHAPE, make_frames

from astrokit.calibration import make_master_dark
from astrokit.io import SerReader, read_fits, write_fits, write_ser
from astrokit.jobs import PipelineJob, TaskJob
from astrokit.pipeline import PipelineInputs, PipelineSettings, run_pipeline, task_calibrate, task_master, task_register, task_stack
from astrokit.stacking import stack_lights

NAMES = ["한글 폴더", "日本語フォルダ", "emoji 🌌 (별) & [folder]", "새 폴더/하위 폴더/세 번째"]


@pytest.fixture(params=NAMES, ids=["korean", "japanese", "emoji-and-brackets", "nested-korean"])
def folder(request, tmp_path):
    path = tmp_path / request.param
    path.mkdir(parents=True)
    return path


def wait(job, limit=240.0):
    events = []
    deadline = time.monotonic() + limit
    while not job.finished:
        assert time.monotonic() < deadline, f"no result within {limit} s: {events[-3:]}"
        events += job.poll()
        time.sleep(0.05)
    return events


def test_fits_round_trip_with_korean_file_and_folder_names(folder):
    data = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 100)
    path = folder / "별 사진 M51 (1번).fits"
    write_fits(path, data, {"OBJECT": "Whirlpool", "BAYERPAT": "RGGB"})
    image = read_fits(path)
    assert np.array_equal(image.data, data) and image.header["BAYERPAT"] == "RGGB"
    cube = folder / "컬러.fits"
    write_fits(cube, np.zeros((3, 8, 8), np.float32))
    assert read_fits(cube).data.shape == (3, 8, 8)


def test_ser_files_in_korean_folders(folder):
    frames = [np.full((6, 8), 1000 * (i + 1), np.uint16) for i in range(3)]
    path = folder / "태양 영상.ser"
    write_ser(path, frames, observer="관측자")
    with SerReader(path) as ser:
        assert len(ser) == 3 and np.array_equal(ser.read_frame(2), frames[2]) and ser.header.observer == "관측자"


def test_master_calibration_and_stacking_in_korean_folders(folder):
    paths, *_ = make_frames(folder, 10, name="라이트_")
    assert all(not p.name.isascii() for p in paths)
    master = make_master_dark(paths)
    assert master.data.shape == SHAPE
    result = stack_lights(paths, reference=5)
    assert result.data.shape == SHAPE and len(result.used) == 10


def test_colour_stack_in_a_korean_folder(folder):
    paths, *_ = make_colour_frames(folder, n=6, name="색깔_")
    assert stack_lights(paths, bayer="auto", auto_winsorize=False).data.shape == (3,) + SHAPE


def test_every_step_task_reads_and_writes_korean_paths(folder):
    data = make_dataset(folder / "원본 데이터", n_lights=6)
    out = folder / "결과 폴더"
    settings = PipelineSettings()
    bias = task_master("dark", data["darks"], settings, out)
    assert bias.outputs[0].parent == out and bias.outputs[0].exists()
    calibrated = task_calibrate(data["lights"], {"dark": bias.outputs[0]}, settings, out)
    registered = task_register(calibrated.outputs, settings, out)
    final = task_stack(registered.outputs, settings, out / "합성 결과.fits")
    assert (out / "합성 결과.fits").exists() and read_fits(final.outputs[0]).data.shape == SHAPE


def test_one_pass_pipeline_in_korean_folders(folder):
    data = make_dataset(folder / "촬영 데이터", n_lights=6)
    output = folder / "출력" / "스택.fits"
    result = run_pipeline(PipelineInputs(lights=data["lights"], darks=data["darks"], flats=data["flats"]),
                          PipelineSettings(), output)
    assert result.output == output and output.exists() and result.frames_used == 6
    assert all(p.exists() for p in result.masters.values())


def test_the_worker_process_runs_a_job_on_korean_paths(tmp_path):
    """A real second process (spawned, as in the app) gets the paths as arguments and writes to a Korean folder."""
    root = tmp_path / "한글 경로 테스트 🌠"
    data = make_dataset(root / "원본", n_lights=6)
    output = root / "결과 폴더" / "스택 결과.fits"
    job = PipelineJob(PipelineInputs(lights=data["lights"], darks=data["darks"]), PipelineSettings(), output)
    job.start()
    events = wait(job)
    assert events[-1][0] == "done", events[-1]
    assert output.exists() and read_fits(output).data.shape == SHAPE
    # a step job through the same worker machinery, with the library's own file name patterns
    step = TaskJob("master", ("dark", data["darks"], PipelineSettings(), root / "마스터"))
    step.start()
    done = wait(step)[-1]
    assert done[0] == "done" and (root / "마스터" / "master_dark.fits").exists()


def test_the_image_library_remembers_korean_paths(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from astrokit.gui.library_panel import LibraryPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None
    image = tmp_path / "내 은하" / "소용돌이 은하.fits"
    write_fits(image, np.zeros((4, 4), np.uint16)) if image.parent.mkdir(parents=True) is None else None
    store = tmp_path / "설정 폴더" / "image_library.json"
    first = LibraryPanel(store=store)
    assert first.add_image(image)
    second = LibraryPanel(store=store)  # a new session reads the file back
    assert second.images() == [image]
    assert "소용돌이" in store.read_text(encoding="utf-8")
