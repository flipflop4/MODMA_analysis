#!/usr/bin/env python
"""Extract acoustic features for every combined WAV and merge with subject info.

Outputs:
    results/all_acoustic_features.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.features import (
    extract_features_dataframe,
    load_subjects,
    merge_features_with_subjects,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio", type=Path,
        default=ROOT / "854301_Audio_Lanzhou_2015_Combined",
        help="Directory containing <id>/<id>_combined.wav files.",
    )
    parser.add_argument(
        "--subjects", type=Path,
        default=ROOT / "data" / "subjects_info.csv",
        help="Subjects metadata CSV.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "all_acoustic_features.csv",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not args.audio.exists():
        sys.exit(f"No audio under {args.audio}. Run scripts/prepare_audio.py first.")

    features_df = extract_features_dataframe(args.audio)
    subjects_df = load_subjects(args.subjects)
    merged = merge_features_with_subjects(features_df, subjects_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"Saved {len(merged)} rows × {merged.shape[1]} cols -> {args.output}")


if __name__ == "__main__":
    main()
