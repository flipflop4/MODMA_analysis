# Data

## `subjects_info.csv` (not included)

Demographic and clinical labels for the 52 participants in the Lanzhou 2015
MODMA audio cohort — group (MDD vs HC), age, gender, education, and clinical
scale scores (PHQ-9, CTQ-SF, LES, SSRS, GAD-7, PSQI).

This file is **not** redistributed here. It is per-participant clinical data
governed by the MODMA access terms and is not ours to share. Obtain it from
MODMA (below) and place it at `data/subjects_info.csv`; it is gitignored so it
cannot be committed by accident. The pipeline reads it from there.

## Raw audio (not included)

The acoustic waveforms (`854301_Audio_Lanzhou_2015.zip`) are **not** in this
repo because they are clinical recordings of identifiable speech and are
subject to access controls.

Request access from the original authors via the MODMA dataset page:
https://modma.lzu.edu.cn/data/index/

> Cai, H. et al. (2020). MODMA dataset: a Multi-modal Open Dataset for
> Mental-disorder Analysis.

The recordings are identifiable biometric (voice) data of clinical
participants. Use them only under the MODMA access terms and the original
consent, and see the "Responsible use" section of the top-level README — this
project is research/education only and is **not** a diagnostic tool.

Once obtained, place the zip at the repo root:

```
MODMA_analysis/
└── 854301_Audio_Lanzhou_2015.zip
```

Then run:

```bash
python scripts/prepare_audio.py
```

This unzips the archive and concatenates each participant's per-task WAVs into
one `<id>_combined.wav` per subject, written to
`854301_Audio_Lanzhou_2015_Combined/`.

## Derived feature CSVs

After running the feature pipeline, `results/` will contain the files below.
These are **subject-level and gitignored** (they embed clinical scores and, for
intelligibility, verbatim transcriptions) — they stay on your machine and are
never committed:

- `all_acoustic_features.csv` — librosa features merged with subject info
- `speech_intelligibility.csv` — Whisper-based consistency scores + transcripts
- `all_acoustic_features_with_intelligibility.csv` — merged dataset used for
  all downstream analysis
