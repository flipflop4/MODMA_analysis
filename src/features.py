"""Acoustic feature extraction with librosa.

Computes a 37-dimensional feature vector per audio file: duration, pitch stats,
spectral statistics (centroid / bandwidth / rolloff), zero-crossing rate, RMS
energy, 13 MFCC means and SDs, and rough speech-rate / pause descriptors.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

N_MFCC = 13


def extract_acoustic_features(audio_path: Path | str) -> dict[str, float]:
    """Return a flat dict of acoustic features for one audio file."""
    audio_path = Path(audio_path)
    y, sr = librosa.load(audio_path, sr=None)

    features: dict[str, float] = {}
    features["duration"] = float(librosa.get_duration(y=y, sr=sr))

    # Pitch (piptrack thresholded by median magnitude — keeps the original method)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    voiced = pitches[(magnitudes > np.median(magnitudes)) & (pitches > 0)]
    if voiced.size:
        features["pitch_mean"] = float(voiced.mean())
        features["pitch_std"] = float(voiced.std())
        features["pitch_min"] = float(voiced.min())
        features["pitch_max"] = float(voiced.max())
    else:
        features.update(pitch_mean=0.0, pitch_std=0.0, pitch_min=0.0, pitch_max=0.0)

    # Spectral shape
    for name, fn in (
        ("spec_centroid", librosa.feature.spectral_centroid),
        ("spec_bandwidth", librosa.feature.spectral_bandwidth),
        ("spec_rolloff", librosa.feature.spectral_rolloff),
    ):
        vals = fn(y=y, sr=sr)[0]
        features[f"{name}_mean"] = float(vals.mean())
        features[f"{name}_std"] = float(vals.std())

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features["zcr_mean"] = float(zcr.mean())
    features["zcr_std"] = float(zcr.std())

    rms = librosa.feature.rms(y=y)[0]
    features["rms_mean"] = float(rms.mean())
    features["rms_std"] = float(rms.std())

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    for i in range(N_MFCC):
        features[f"mfcc_{i + 1}_mean"] = float(mfccs[i].mean())
        features[f"mfcc_{i + 1}_std"] = float(mfccs[i].std())

    # Speech rate proxy: onsets per second.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    features["speech_rate"] = float(len(onsets) / features["duration"]) if features["duration"] else 0.0

    # Pause descriptors: frames where RMS < 50% of mean RMS, converted to seconds.
    pause_mask = rms < (rms.mean() * 0.5)
    pause_seconds = float(pause_mask.sum() * librosa.frames_to_time(1, sr=sr))
    features["pause_duration"] = pause_seconds
    features["pause_ratio"] = pause_seconds / features["duration"] if features["duration"] else 0.0

    return features


def find_combined_wavs(audio_root: Path | str) -> list[tuple[str, Path]]:
    """Walk ``audio_root`` and return ``(participant_id, path)`` for each ``*_combined.wav``."""
    audio_root = Path(audio_root)
    pairs: list[tuple[str, Path]] = []
    for path in sorted(audio_root.rglob("*_combined.wav")):
        pairs.append((path.parent.name, path))
    return pairs


def extract_features_dataframe(audio_root: Path | str) -> pd.DataFrame:
    """Run :func:`extract_acoustic_features` over every combined WAV under ``audio_root``."""
    rows: list[dict[str, float | str]] = []
    pairs = find_combined_wavs(audio_root)
    for participant_id, path in tqdm(pairs, desc="Extracting features"):
        try:
            row = extract_acoustic_features(path)
        except Exception as exc:  # noqa: BLE001
            logger.error("Feature extraction failed for %s: %s", path, exc)
            continue
        row["participant_id"] = participant_id
        rows.append(row)
    return pd.DataFrame(rows)


SUBJECTS_RENAME: dict[str, str] = {
    "subject id": "subject_id",
    "education（years）": "education_years",  # original CSV uses full-width parens
}


def load_subjects(csv_path: Path | str) -> pd.DataFrame:
    """Load subject metadata, dropping the stray unnamed columns and the legend rows."""
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.rename(columns=SUBJECTS_RENAME)
    # The dataset distributor appended an abbreviation legend in the right-hand columns;
    # after dropping the Unnamed columns the legend rows are gone too. Trim to real rows.
    df = df.dropna(subset=["subject_id"]).reset_index(drop=True)
    df["subject_id"] = df["subject_id"].astype("int64")
    return df


def merge_features_with_subjects(
    features_df: pd.DataFrame, subjects_df: pd.DataFrame
) -> pd.DataFrame:
    """Join the acoustic-feature DataFrame to subject metadata on participant ID."""
    out = features_df.copy()
    out["participant_id"] = out["participant_id"].astype("int64")
    return out.merge(subjects_df, left_on="participant_id", right_on="subject_id", how="left")


ACOUSTIC_FEATURE_COLUMNS: list[str] = [
    "duration",
    "pitch_mean", "pitch_std", "pitch_min", "pitch_max",
    "spec_centroid_mean", "spec_centroid_std",
    "spec_bandwidth_mean", "spec_bandwidth_std",
    "spec_rolloff_mean", "spec_rolloff_std",
    "zcr_mean", "zcr_std",
    "rms_mean", "rms_std",
    *[f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)],
    *[f"mfcc_{i}_std" for i in range(1, N_MFCC + 1)],
    "speech_rate", "pause_duration", "pause_ratio",
]


def acoustic_mean_columns() -> list[str]:
    """Subset of features used as 'summary' inputs (means only, no SDs)."""
    return [c for c in ACOUSTIC_FEATURE_COLUMNS if c.endswith("_mean") or c in {
        "duration", "speech_rate", "pause_duration", "pause_ratio",
        "pitch_min", "pitch_max",
    }]


def acoustic_columns(df: pd.DataFrame, columns: Iterable[str] | None = None) -> list[str]:
    """Return the subset of ``columns`` that exist in ``df``."""
    cols = list(columns) if columns is not None else ACOUSTIC_FEATURE_COLUMNS
    return [c for c in cols if c in df.columns]
