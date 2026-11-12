"""Background extraction with a GraXpert AI model: the plumbing is tested with a stand-in model, the real model (if this
machine has GraXpert's) is tested for what it must do: give a known gradient back."""

import os

import numpy as np
import pytest

from astrokit import ai_background
from astrokit.ai_background import AIUnavailable, ai_surfaces, find_model
from astrokit.background import BackgroundSettings, extract_background


class FakeSession:
    """Answers with its own input: the 'background' of the stretched picture is the picture itself."""

    class _Tensor:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def __init__(self, shape=(None, 256, 256, 3)):
        self._shape = list(shape)
        self.calls = []

    def get_inputs(self):
        return [self._Tensor("gen_input_image", self._shape)]

    def get_outputs(self):
        return [self._Tensor("sequential_15", self._shape)]

    def run(self, outputs, feed):
        batch = feed["gen_input_image"]
        self.calls.append(batch.copy())
        return [batch]


@pytest.fixture
def fake_model(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"not a real model")
    session = FakeSession()
    monkeypatch.setattr(ai_background, "_session", lambda p: session)
    return path, session


def tilted(h=300, w=420, low=1000.0, high=1400.0):
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :] * np.ones((h, 1), np.float32)
    return (low + (high - low) * x).astype(np.float32)


def test_the_stretch_is_undone_so_the_stand_in_model_returns_the_picture(fake_model):
    path, session = fake_model
    image = tilted()
    surface = ai_surfaces(image, path)
    assert surface.shape == image.shape and surface.dtype == np.float32
    inner = (slice(10, -10), slice(10, -10))
    assert np.abs(surface[inner] - image[inner]).max() < 0.01 * (image.max() - image.min())
    batch = session.calls[0]
    assert batch.shape == (1, 256, 256, 3) and batch.dtype == np.float32
    assert np.array_equal(batch[..., 0], batch[..., 1]) and np.array_equal(batch[..., 1], batch[..., 2])  # mono: copied
    assert 0.0 <= batch.min() and batch.max() <= 1.0


def test_the_sky_is_stretched_to_a_quarter_brightness(fake_model):
    path, session = fake_model
    rng = np.random.default_rng(0)
    image = (5000 + rng.normal(0, 30, (200, 300))).astype(np.float32)
    ai_surfaces(image, path)
    assert np.median(session.calls[0][..., 0]) == pytest.approx(0.25, abs=0.02)


def test_a_colour_image_travels_as_three_channels_each_stretched_on_its_own(fake_model):
    path, session = fake_model
    rgb = np.stack([tilted(low=500, high=600), tilted(low=4000, high=4400), tilted(low=900, high=1500)])
    surface = ai_surfaces(rgb, path)
    assert surface.shape == rgb.shape and len(session.calls) == 1
    batch = session.calls[0]
    assert batch.shape == (1, 256, 256, 3)
    for c in range(3):  # every channel comes back in its own units
        assert np.abs(surface[c][10:-10, 10:-10] - rgb[c][10:-10, 10:-10]).max() < 0.02 * (rgb[c].max() - rgb[c].min())
    assert abs(float(np.median(batch[..., 0])) - float(np.median(batch[..., 1]))) < 0.05  # skies end up equally bright


def test_other_channel_counts_run_channel_by_channel(fake_model):
    path, session = fake_model
    stack = np.stack([tilted(), tilted(low=2000, high=2100)])
    assert ai_surfaces(stack, path).shape == stack.shape and len(session.calls) == 2


def test_missing_pixels_do_not_break_it_and_stay_missing_in_the_result(fake_model):
    path, _ = fake_model
    image = tilted()
    image[:20, :30] = np.nan
    surface = ai_surfaces(image, path)
    assert np.isfinite(surface).all()  # the surface itself is smooth and complete
    result = extract_background(image, BackgroundSettings(model="ai", ai_model=str(path)))
    assert np.isnan(result.corrected[:20, :30]).all() and np.isfinite(result.corrected[100:, 100:]).all()


def test_extract_background_with_the_ai_model_subtracts_or_divides(fake_model):
    path, _ = fake_model
    image = tilted(low=1000, high=1400)
    for correction in ("subtract", "divide"):
        result = extract_background(image, BackgroundSettings(model="ai", correction=correction, ai_model=str(path)))
        corrected = result.corrected[10:-10, 10:-10]
        assert result.samples == [] and result.used == 0 and result.total == 0
        assert result.background.shape == image.shape and len(result.sky_level) == 1
        # the whole picture is "background", so what is left is flat at the kept sky level
        assert np.ptp(corrected) < 0.02 * 400 + 1e-3 * 1200
        assert abs(float(np.median(corrected)) - result.sky_level[0]) < 0.01 * result.sky_level[0]


def test_progress_is_reported(fake_model):
    path, _ = fake_model
    seen = []
    extract_background(tilted(), BackgroundSettings(model="ai", ai_model=str(path)), progress=lambda s, d, t: seen.append(s))
    assert "infer" in seen and "apply" in seen


# -- finding the model, and the ways it can be missing ----------------------------------------------------------


def test_the_newest_graxpert_model_is_found(tmp_path, monkeypatch):
    base = tmp_path / "GraXpert" / "GraXpert" / "bge-ai-models"
    for version in ("1.0.1", "1.2.0", "1.10.0", "0.9.9"):
        (base / version).mkdir(parents=True)
        (base / version / "model.onnx").write_bytes(b"x")
    (base / "2.0.0").mkdir()  # a folder without a model is ignored
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(ai_background.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    assert find_model().parent.name == "1.10.0"  # compared as numbers, not text


def test_a_model_chosen_by_hand_wins_and_a_wrong_path_means_none(tmp_path):
    mine = tmp_path / "내 모델" / "배경.onnx"
    mine.parent.mkdir()
    mine.write_bytes(b"x")
    assert find_model(mine) == mine and find_model(str(mine)) == mine
    assert find_model(tmp_path / "missing.onnx") is None


def test_no_model_file_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(ai_background.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    with pytest.raises(AIUnavailable, match="모델 파일을 찾지"):
        ai_surfaces(tilted())
    with pytest.raises(AIUnavailable, match="모델 파일을 찾지"):
        extract_background(tilted(), BackgroundSettings(model="ai", ai_model=str(tmp_path / "x.onnx")))


def test_a_file_that_is_not_a_model_is_refused(tmp_path):
    bogus = tmp_path / "model.onnx"
    bogus.write_bytes(b"this is not an onnx file")
    ai_background._sessions.clear()
    with pytest.raises(AIUnavailable, match="열 수 없습니다|onnxruntime"):
        ai_surfaces(tilted(), bogus)


def test_a_model_with_another_input_shape_is_refused(tmp_path, monkeypatch):
    class Odd(FakeSession):
        pass

    path = tmp_path / "m.onnx"
    path.write_bytes(b"x")
    # run the real shape check on a session that reports a different input
    odd = Odd(shape=(None, 128, 128, 1))

    class FakeOrt:
        SessionOptions = type("SessionOptions", (), {})

        @staticmethod
        def InferenceSession(*a, **k):
            return odd

    import sys

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)
    ai_background._sessions.clear()
    with pytest.raises(AIUnavailable, match="배경 추출 모델이 아닌"):
        ai_surfaces(tilted(), path)
    ai_background._sessions.clear()


def test_without_onnxruntime_the_error_says_how_to_install_it(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def refuse(name, *a, **k):
        if name == "onnxruntime":
            raise ImportError("no onnxruntime")
        return real_import(name, *a, **k)

    path = tmp_path / "m.onnx"
    path.write_bytes(b"x")
    ai_background._sessions.clear()
    monkeypatch.setattr(builtins, "__import__", refuse)
    assert ai_background.runtime_available() is False
    with pytest.raises(AIUnavailable, match="pip install onnxruntime"):
        ai_surfaces(tilted(), path)


def test_settings_know_the_ai_model():
    BackgroundSettings(model="ai").validate()
    with pytest.raises(ValueError):
        BackgroundSettings(model="magic").validate()


# -- the real model ---------------------------------------------------------------------------------------------

REAL = find_model() if ai_background.runtime_available() else None
needs_model = pytest.mark.skipif(REAL is None, reason="GraXpert's background model (and onnxruntime) are not on this machine")


@needs_model
def test_the_real_model_gives_a_known_gradient_back():
    rng = np.random.default_rng(3)
    h, w = 512, 768
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = 3000.0
    stars = np.zeros((h, w), np.float32)
    for _ in range(60):
        x, y, f = rng.uniform(10, w - 10), rng.uniform(10, h - 10), rng.uniform(300, 3000)
        stars += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5**2))
    base = (sky + stars + rng.normal(0, 25, (h, w))).astype(np.float32)
    gradient = (sky * (0.05 * (xx / w - 0.5) + 0.04 * (yy / h - 0.5) + 0.07 * np.exp(-((xx / (0.4 * w)) ** 2 + (yy / (0.4 * h)) ** 2)))).astype(np.float32)
    recovered = ai_surfaces(base + gradient) - ai_surfaces(base)
    d, g = recovered - recovered.mean(), gradient - gradient.mean()
    error = float(np.sqrt(np.mean((d - g) ** 2)) / np.sqrt(np.mean(g**2)))
    assert error < 0.15, f"the model returned the gradient with {error:.0%} error"


@needs_model
def test_the_real_model_flattens_a_sky_and_leaves_stars_alone():
    rng = np.random.default_rng(4)
    h, w = 400, 600
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = 2000.0
    gradient = sky * 0.08 * (xx / w) + sky * 0.05 * np.exp(-(((xx - w) / (0.4 * w)) ** 2 + (yy / (0.4 * h)) ** 2))
    star = 4000.0 * np.exp(-((xx - 300) ** 2 + (yy - 200) ** 2) / (2 * 2.0**2))
    image = (sky + gradient + star + rng.normal(0, 20, (h, w))).astype(np.float32)
    result = extract_background(image, BackgroundSettings(model="ai"))
    left, right = result.corrected[:, :100].mean(), result.corrected[:, -100:].mean()
    assert abs(left - right) < 0.3 * (image[:, -100:].mean() - image[:, :100].mean())  # the tilt is mostly gone
    peak_before, peak_after = image[190:210, 290:310].max(), result.corrected[190:210, 290:310].max()
    assert abs((peak_after - np.median(result.corrected)) - (peak_before - np.median(image))) < 0.05 * 4000  # the star keeps its height
    assert os.path.isfile(REAL)
