#!/usr/bin/env python
"""Unzip raw Lanzhou audio and concatenate per-subject WAVs.

Usage:
    python scripts/prepare_audio.py [--zip PATH] [--combined-out DIR]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.audio_prep import combine_subject_wavs, extract_zip

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip", type=Path,
        default=ROOT / "854301_Audio_Lanzhou_2015.zip",
        help="Path to the raw Lanzhou dataset zip.",
    )
    parser.add_argument(
        "--extracted", type=Path,
        default=ROOT / "854301_Audio_Lanzhou_2015",
        help="Where to unzip the dataset.",
    )
    parser.add_argument(
        "--combined-out", type=Path,
        default=ROOT / "854301_Audio_Lanzhou_2015_Combined",
        help="Where to write <id>_combined.wav files.",
    )
    parser.add_argument(
        "--source-subdir", default="audio_lanzhou_2015",
        help="Subdirectory inside the unzipped archive that contains subject dirs.",
    )
    parser.add_argument("--skip-unzip", action="store_true", help="Reuse already-extracted dir.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not args.skip_unzip:
        if not args.zip.exists():
            sys.exit(f"Zip not found at {args.zip}. See data/README.md to obtain the dataset.")
        extract_zip(args.zip, args.extracted)

    source = args.extracted / args.source_subdir
    if not source.exists():
        sys.exit(f"Expected subject directories under {source}, but it does not exist.")

    combine_subject_wavs(source, args.combined_out)
    print(f"Wrote combined WAVs to {args.combined_out}")


if __name__ == "__main__":
    main()
