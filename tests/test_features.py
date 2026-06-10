"""Smoke tests for the feature pipeline using synthetic audio."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from src.features import ACOUSTIC_FEATURE_COLUMNS, extract_acoustic_features
from src.intelligibility import normalized_levenshtein


def _write_tone_wav(path: Path, freq_hz: float = 220.0, duration_s: float = 2.0, sr: int = 16000) -> None:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    samples = (0.4 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    pcm = (samples * (2**15 - 1)).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def test_extract_acoustic_features_returns_all_columns(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    _write_tone_wav(wav_path)

    features = extract_acoustic_features(wav_path)

    missing = [c for c in ACOUSTIC_FEATURE_COLUMNS if c not in features]
    assert not missing, f"Missing keys: {missing}"
    assert features["duration"] == pytest.approx(2.0, abs=0.05)
    assert features["pitch_mean"] > 0
    # All values finite (no NaN/inf)
    assert all(np.isfinite(v) for v in features.values()), "Non-finite feature value"


def test_normalized_levenshtein_bounds() -> None:
    assert normalized_levenshtein("", "") == 0.0
    assert normalized_levenshtein("abc", "abc") == 0.0
    assert normalized_levenshtein("abc", "xyz") == 1.0
    # Edit distance 1 over length 3 → 1/3
    assert normalized_levenshtein("abc", "abd") == pytest.approx(1 / 3)
