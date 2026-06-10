#!/usr/bin/env python
"""Compute Whisper-based speech intelligibility scores per subject.

Outputs:
    results/speech_intelligibility.csv
    results/all_acoustic_features_with_intelligibility.csv (merged with acoustic features)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.intelligibility import score_all_files

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio", type=Path,
        default=ROOT / "854301_Audio_Lanzhou_2015_Combined",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "speech_intelligibility.csv",
    )
    parser.add_argument(
        "--features-csv", type=Path,
        default=ROOT / "results" / "all_acoustic_features.csv",
        help="Acoustic features to merge against.",
    )
    parser.add_argument(
        "--merged-out", type=Path,
        default=ROOT / "results" / "all_acoustic_features_with_intelligibility.csv",
    )
    parser.add_argument("--model", default="tiny", help="Whisper model name.")
    parser.add_argument("--trials", type=int, default=3, help="Decodings per file.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not args.audio.exists():
        sys.exit(f"No audio under {args.audio}. Run scripts/prepare_audio.py first.")

    intel_df = score_all_files(
        args.audio, args.output, model_name=args.model, n_trials=args.trials
    )
    intel_df["participant_id"] = intel_df["participant_id"].astype("int64")

    if args.features_csv.exists():
        features_df = pd.read_csv(args.features_csv)
        features_df["participant_id"] = features_df["participant_id"].astype("int64")
        merged = features_df.merge(
            intel_df[["participant_id", "speech_intelligibility"]],
            on="participant_id", how="left",
        )
        args.merged_out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(args.merged_out, index=False)
        print(f"Merged file -> {args.merged_out}")
    else:
        print(f"No acoustic-features CSV at {args.features_csv}; skipped merge.")

    print(f"Intelligibility CSV -> {args.output}")


if __name__ == "__main__":
    main()
