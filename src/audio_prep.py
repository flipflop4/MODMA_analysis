"""Unzip the raw dataset and concatenate per-task WAVs into one file per subject."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

from pydub import AudioSegment

logger = logging.getLogger(__name__)


def extract_zip(zip_path: Path | str, extract_dir: Path | str | None = None) -> Path:
    """Unzip the raw Lanzhou dataset.

    Parameters
    ----------
    zip_path : path to ``854301_Audio_Lanzhou_2015.zip``.
    extract_dir : destination dir. Defaults to ``<zip_path stem>/``.
    """
    zip_path = Path(zip_path)
    if extract_dir is None:
        extract_dir = zip_path.with_suffix("")
    extract_dir = Path(extract_dir)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    logger.info("Extracted %s -> %s", zip_path, extract_dir)
    return extract_dir


def combine_subject_wavs(source_dir: Path | str, output_dir: Path | str) -> list[Path]:
    """Concatenate each subject's per-task WAVs into one ``<id>_combined.wav``.

    Subject directories are identified by names starting with ``0``. WAVs inside
    each subject directory are concatenated in numeric filename order. Subjects
    with no readable WAVs are skipped.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subject_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir() and p.name.startswith("0"))
    logger.info("Found %d subject directories under %s", len(subject_dirs), source_dir)

    written: list[Path] = []
    for subject_dir in subject_dirs:
        wav_files = sorted(
            subject_dir.glob("*.wav"),
            key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
        )
        if not wav_files:
            logger.warning("No WAVs in %s — skipping", subject_dir.name)
            continue

        combined: AudioSegment | None = None
        for wav in wav_files:
            try:
                segment = AudioSegment.from_wav(wav)
            except Exception as exc:  # noqa: BLE001 — pydub raises base Exception
                logger.error("Could not read %s: %s", wav, exc)
                continue
            combined = segment if combined is None else combined + segment

        if combined is None:
            logger.error("No readable WAVs for %s", subject_dir.name)
            continue

        out_subject_dir = output_dir / subject_dir.name
        out_subject_dir.mkdir(exist_ok=True)
        out_path = out_subject_dir / f"{subject_dir.name}_combined.wav"
        combined.export(out_path, format="wav")
        written.append(out_path)
        logger.info("Wrote %s (%d source files)", out_path, len(wav_files))

    return written
