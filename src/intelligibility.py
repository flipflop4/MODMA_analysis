"""Whisper-based speech intelligibility scores.

We define intelligibility as the consistency of Whisper transcriptions of the
same audio file across repeated decodings. Two transcriptions of clearer speech
should agree; smudgy or dysprosodic speech yields different decodings, so a
higher normalized Levenshtein distance between trials implies lower
intelligibility.

    intelligibility = 1 - mean(normalized_levenshtein(t_i, t_j))   over pairs (i, j)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from Levenshtein import distance as levenshtein_distance
from tqdm import tqdm

if TYPE_CHECKING:  # `whisper` pulls in torch; import it lazily so `import src` stays light
    import whisper

logger = logging.getLogger(__name__)


def normalized_levenshtein(a: str, b: str) -> float:
    """Levenshtein distance normalized by the longer string. 0 when both empty."""
    if not a and not b:
        return 0.0
    return levenshtein_distance(a, b) / max(len(a), len(b))


@dataclass
class IntelligibilityResult:
    participant_id: str
    score: float
    transcriptions: list[str]
    mean_distance: float


def score_audio_file(
    audio_path: Path | str,
    model: whisper.Whisper,
    n_trials: int = 3,
) -> IntelligibilityResult:
    """Run ``n_trials`` Whisper decodings and return an intelligibility score."""
    audio_path = Path(audio_path)
    transcriptions = [
        model.transcribe(str(audio_path))["text"].strip().lower()
        for _ in range(n_trials)
    ]
    distances = [
        normalized_levenshtein(a, b) for a, b in combinations(transcriptions, 2)
    ]
    mean_distance = float(np.mean(distances)) if distances else 0.0
    return IntelligibilityResult(
        participant_id=audio_path.parent.name,
        score=1.0 - mean_distance,
        transcriptions=transcriptions,
        mean_distance=mean_distance,
    )


def score_all_files(
    audio_root: Path | str,
    output_csv: Path | str,
    model_name: str = "tiny",
    n_trials: int = 3,
) -> pd.DataFrame:
    """Score every ``*_combined.wav`` under ``audio_root`` and stream results to disk."""
    import whisper  # heavy (pulls in torch); imported here rather than at module load

    from .features import find_combined_wavs  # avoid circular at import time

    audio_root = Path(audio_root)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Whisper model: %s", model_name)
    model = whisper.load_model(model_name)

    pairs = find_combined_wavs(audio_root)
    rows: list[dict] = []
    for participant_id, path in tqdm(pairs, desc="Scoring intelligibility"):
        try:
            result = score_audio_file(path, model, n_trials=n_trials)
        except Exception as exc:  # noqa: BLE001
            logger.error("Whisper failed for %s: %s", path, exc)
            continue
        rows.append(
            {
                "participant_id": participant_id,
                "speech_intelligibility": result.score,
                "transcriptions": result.transcriptions,
                "mean_distance": result.mean_distance,
            }
        )
        # Stream partial results to disk so a crash doesn't lose hours of compute.
        pd.DataFrame(rows).to_csv(output_csv, index=False)

    return pd.DataFrame(rows)
