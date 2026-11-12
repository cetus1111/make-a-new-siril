"""Noise reduction: the wavelet filter, the tiling around the AI model (with a stand-in model), and the real model if present."""

import numpy as np
import pytest

from astrokit import ai_denoise
from astrokit.ai_denoise import AIUnavailable, estimate_noise, find_model, tile_count
from astrokit.denoise import DenoiseSettings, denoise_image, wavelet_denoise_plane


def star_field(h=240, w=320, sigma=60.0, seed=0, stars=25):
    """A clean sky with stars and a gentle nebula, and the same with Gaussian noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = 3000 + 40 * (xx / w) + 150 * np.exp(-(((xx - w / 2) / 70) ** 2 + ((yy - h / 2) / 50) ** 2))
    peaks = []
    for _ in range(stars):
        x, y, f = rng.uniform(12, w - 12), rng.uniform(12, h - 12), rng.uniform(4000, 20000)
        clean = clean + f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6**2)) / (2 * np.pi * 1.6**2)
        peaks.append((int(round(y)), int(round(x))))
    noisy = (clean + rng.normal(0, sigma, clean.shape)).astype(np.float32)
    return clean.astype(np.float32), noisy, peaks


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# -- the noise estimate -----------------------------------------------------------------------------------------


def test_noise_is_measured_from_neighbouring_pixels_and_ignores_structure():
    clean, noisy, _ = star_field(sigma=50.0)
    assert estimate_noise(noisy) == pytest.approx(50.0, rel=0.06)
    assert estimate_noise(clean) < 5.0  # stars and a nebula are not noise
    tilted = noisy + np.linspace(0, 2000, noisy.shape[1], dtype=np.float32)[None, :]
    assert estimate_noise(tilted) == pytest.approx(50.0, rel=0.06)  # nor is a gradient
    assert estimate_noise(np.full((10, 10), np.nan, np.float32)) == 0.0


# -- the wavelet filter ------------------------------------------------------------------------------------------


def test_the_wavelet_filter_removes_most_of_the_noise_and_keeps_the_stars():
    clean, noisy, peaks = star_field(sigma=60.0)
    result = wavelet_denoise_plane(noisy)
    assert rmse(result, clean) < 0.3 * rmse(noisy, clean)
    kept = np.median([(result[y - 1:y + 2, x - 1:x + 2].max() - 3000) / (clean[y - 1:y + 2, x - 1:x + 2].max() - 3000) for y, x in peaks])
    assert kept > 0.85  # bright stars hardly lose height
    assert result.dtype == np.float32 and abs(float(result.mean()) - float(noisy.mean())) < 3  # no brightness shift


def test_strength_blends_result_and_original():
    clean, noisy, _ = star_field()
    full, half, none = (wavelet_denoise_plane(noisy, s) for s in (1.0, 0.5, 0.0))
    assert np.allclose(none, noisy, atol=1e-3)
    assert np.allclose(half, 0.5 * full + 0.5 * noisy, atol=1e-2)
    assert rmse(full, clean) < rmse(half, clean) < rmse(noisy, clean)


def test_missing_pixels_stay_missing_and_do_not_spread():
    clean, noisy, _ = star_field()
    noisy[:20, :30] = np.nan
    result = wavelet_denoise_plane(noisy)
    assert np.isnan(result[:20, :30]).all() and np.isfinite(result[30:, 40:]).all()
    assert wavelet_denoise_plane(np.full((8, 8), np.nan, np.float32)).shape == (8, 8)


def test_a_noise_free_image_is_left_alone():
    clean, _, _ = star_field()
    assert rmse(wavelet_denoise_plane(clean), clean) < 2.0


def test_denoise_image_handles_mono_and_colour_and_reports_noise():
    clean, noisy, _ = star_field(sigma=60)
    mono = denoise_image(noisy, DenoiseSettings(method="wavelet"))
    assert mono.corrected.shape == noisy.shape and mono.noise_after[0] < 0.5 * mono.noise_before[0]
    rgb = np.stack([noisy, noisy * 0.8, noisy * 1.1])
    seen = []
    colour = denoise_image(rgb, DenoiseSettings(method="wavelet"), progress=lambda s, d, t: seen.append((s, d, t)))
    assert colour.corrected.shape == rgb.shape and len(colour.noise_before) == 3 and seen[-1] == ("denoise", 3, 3)


def test_settings_are_checked_and_cancelling_works():
    for bad in (DenoiseSettings(method="magic"), DenoiseSettings(strength=1.5), DenoiseSettings(overlap=2)):
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError):
        denoise_image(np.zeros((2, 2, 2, 2), np.float32))
    with pytest.raises(InterruptedError):
        denoise_image(np.stack([star_field()[1]] * 3), DenoiseSettings(method="wavelet"), should_cancel=lambda: True)


# -- the AI model, with a stand-in -------------------------------------------------------------------------------


class FakeSession:
    """Answers with a smoothed copy of its input, so the tiling and the scaling can be checked without the real model."""

    class _Tensor:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def __init__(self, shape=(None, 256, 256, 3), identity=True):
        self._shape = list(shape)
        self.identity = identity
        self.batches = []

    def get_inputs(self):
        return [self._Tensor("gen_input_image", self._shape)]

    def get_outputs(self):
        return [self._Tensor("output", self._shape)]

    def run(self, outputs, feed):
        batch = feed["gen_input_image"]
        self.batches.append(batch.copy())
        return [batch.copy() if self.identity else np.zeros_like(batch)]


@pytest.fixture
def fake_model(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"not a real model")
    session = FakeSession()
    monkeypatch.setattr(ai_denoise, "_session", lambda p: session)
    return path, session


def test_the_identity_model_returns_the_image_through_the_tiling(fake_model):
    path, session = fake_model
    _, noisy, _ = star_field(h=300, w=700)  # several tiles in both directions
    result = ai_denoise.denoise(noisy, path)
    assert result.shape == noisy.shape and result.dtype == np.float32
    assert np.abs(result - noisy).max() < 0.5  # scaled, tiled, blended and scaled back: nothing is lost on the way
    assert sum(len(b) for b in session.batches) == tile_count(300, 700)
    assert all(b.shape[1:] == (256, 256, 3) and b.dtype == np.float32 for b in session.batches)


def test_every_channel_is_scaled_to_noise_units_before_the_model(fake_model):
    path, session = fake_model
    _, noisy, _ = star_field(sigma=80)
    ai_denoise.denoise(noisy, path)
    tile = session.batches[0][0, :, :, 0]
    # the sky is at 0 and the noise is 1/20: the units the model was trained in
    assert abs(float(np.median(tile))) < 0.2 and 0.03 < float(np.std(tile[:100, :100])) < 3.0
    assert np.array_equal(session.batches[0][..., 0], session.batches[0][..., 1])  # mono: copied into all three


def test_a_colour_image_goes_in_as_three_channels_each_with_its_own_scale(fake_model):
    path, session = fake_model
    _, noisy, _ = star_field(sigma=40)
    rgb = np.stack([noisy * 0.5 + 100, noisy, noisy * 1.5 - 300]).astype(np.float32)
    result = ai_denoise.denoise(rgb, path)
    assert result.shape == rgb.shape and np.abs(result - rgb).max() < 1.0
    n = sum(len(b) for b in session.batches)
    assert n == tile_count(240, 320)  # one pass for all three channels
    first = session.batches[0][0]
    medians = [float(np.median(first[..., c])) for c in range(3)]
    assert max(medians) - min(medians) < 0.3  # channels of very different brightness end up on the same footing


def test_other_channel_counts_are_run_one_by_one(fake_model):
    path, session = fake_model
    _, noisy, _ = star_field()
    ai_denoise.denoise(np.stack([noisy, noisy * 2]), path)
    assert sum(len(b) for b in session.batches) == 2 * tile_count(240, 320)


def test_strength_blends_with_the_original(fake_model, monkeypatch):
    path, session = fake_model
    session.identity = False  # a model that wipes everything: the result is a flat sky
    _, noisy, _ = star_field()
    full = ai_denoise.denoise(noisy, path, strength=1.0)
    half = ai_denoise.denoise(noisy, path, strength=0.5)
    none = ai_denoise.denoise(noisy, path, strength=0.0)
    assert full.std() < 5 and np.allclose(none, noisy, atol=1e-3)
    assert np.allclose(half, 0.5 * full + 0.5 * noisy, atol=1e-2)


def test_small_images_are_padded_and_missing_pixels_survive(fake_model):
    path, _ = fake_model
    tiny = star_field(h=100, w=140)[1]
    assert ai_denoise.denoise(tiny, path).shape == tiny.shape
    holey = star_field()[1]
    holey[:10, :10] = np.nan
    result = ai_denoise.denoise(holey, path)
    assert np.isnan(result[:10, :10]).all() and np.isfinite(result[20:, 20:]).all()


def test_tile_positions_cover_the_image_and_the_overlap_changes_the_count():
    assert tile_count(256, 256) == 1 and tile_count(100, 100) == 1
    assert tile_count(2048, 3056, 16) < tile_count(2048, 3056, 32) < tile_count(2048, 3056, 64)
    for length in (257, 300, 1000, 3056):
        starts = ai_denoise._positions(length, 32)
        assert starts[0] == 0 and starts[-1] + 256 == length and all(b > a for a, b in zip(starts, starts[1:]))
        assert all(b - a <= 256 - 32 for a, b in zip(starts, starts[1:]))  # neighbouring tiles overlap by at least 32


def test_progress_and_cancel(fake_model):
    path, _ = fake_model
    seen = []
    ai_denoise.denoise(star_field(h=300, w=700)[1], path, progress=lambda s, d, t: seen.append((s, d, t)))
    assert seen[0][0] == "denoise" and seen[-1][1] == seen[-1][2] == tile_count(300, 700)
    with pytest.raises(InterruptedError):
        ai_denoise.denoise(star_field()[1], path, should_cancel=lambda: True)


def test_argument_errors(fake_model):
    path, _ = fake_model
    image = star_field()[1]
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            ai_denoise.denoise(image, path, strength=bad)
    with pytest.raises(ValueError):
        ai_denoise.denoise(image, path, overlap=2)
    with pytest.raises(ValueError):
        ai_denoise.denoise(np.zeros((1, 2, 3, 4), np.float32), path)


# -- finding the model and the ways it can be missing ----------------------------------------------------------


def test_the_newest_graxpert_denoise_model_is_found(tmp_path, monkeypatch):
    base = tmp_path / "GraXpert" / "GraXpert" / "denoise-ai-models"
    for version in ("1.0.0", "3.0.2", "3.0.10", "2.9.9"):
        (base / version).mkdir(parents=True)
        (base / version / "model.onnx").write_bytes(b"x")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(ai_denoise.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    assert find_model().parent.name == "3.0.10"
    mine = tmp_path / "내 모델" / "노이즈.onnx"
    mine.parent.mkdir()
    mine.write_bytes(b"x")
    assert find_model(mine) == mine and find_model(tmp_path / "missing.onnx") is None


def test_no_model_no_runtime_and_wrong_models_are_clear_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(ai_denoise.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    image = star_field()[1]
    with pytest.raises(AIUnavailable, match="모델 파일을 찾지"):
        ai_denoise.denoise(image)
    bogus = tmp_path / "model.onnx"
    bogus.write_bytes(b"this is not an onnx file")
    ai_denoise._sessions.clear()
    with pytest.raises(AIUnavailable, match="열 수 없습니다|onnxruntime"):
        ai_denoise.denoise(image, bogus)
    odd = FakeSession(shape=(None, 128, 128, 1))

    class FakeOrt:
        SessionOptions = type("SessionOptions", (), {})

        @staticmethod
        def InferenceSession(*a, **k):
            return odd

    import sys

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)
    ai_denoise._sessions.clear()
    with pytest.raises(AIUnavailable, match="노이즈 제거 모델이 아닌"):
        ai_denoise.denoise(image, bogus)
    ai_denoise._sessions.clear()


def test_a_model_that_answers_with_nan_is_refused(tmp_path, monkeypatch):
    class Bad(FakeSession):
        def run(self, outputs, feed):
            return [np.full_like(feed["gen_input_image"], np.nan)]

    monkeypatch.setattr(ai_denoise, "_session", lambda p: Bad())
    path = tmp_path / "m.onnx"
    path.write_bytes(b"x")
    with pytest.raises(AIUnavailable, match="올바르지 않은"):
        ai_denoise.denoise(star_field()[1], path)


def test_dispatch_to_the_ai_model_through_denoise_image(fake_model):
    path, _ = fake_model
    clean, noisy, _ = star_field()
    result = denoise_image(noisy, DenoiseSettings(method="ai", ai_model=str(path), overlap=16))
    assert result.corrected.shape == noisy.shape and len(result.noise_before) == 1


# -- the real model --------------------------------------------------------------------------------------------

REAL = find_model() if ai_denoise.runtime_available() else None
needs_model = pytest.mark.skipif(REAL is None, reason="GraXpert's denoising model (and onnxruntime) are not on this machine")


@needs_model
def test_the_real_model_removes_noise_and_keeps_the_stars():
    clean, noisy, peaks = star_field(h=256, w=320, sigma=80.0, seed=3)
    result = ai_denoise.denoise(noisy)
    assert rmse(result, clean) < 0.25 * rmse(noisy, clean)
    kept = np.median([(result[y - 1:y + 2, x - 1:x + 2].max() - 3000) / (clean[y - 1:y + 2, x - 1:x + 2].max() - 3000) for y, x in peaks])
    assert 0.9 < kept < 1.15
    assert abs(float(result.mean()) - float(clean.mean())) < 5  # no brightness shift


@needs_model
def test_the_real_model_leaves_no_seams_between_tiles():
    clean, noisy, _ = star_field(h=300, w=520, sigma=80.0, seed=4)
    result = ai_denoise.denoise(noisy, overlap=32)
    error = result - clean
    stride = 256 - 32
    joins = np.zeros(error.shape, bool)
    for x in range(stride, 520 - 128, stride):
        joins[:, x + 12:x + 20] = True
    assert float(np.sqrt(np.mean(error[joins] ** 2))) < 1.5 * float(np.sqrt(np.mean(error[~joins] ** 2)))
