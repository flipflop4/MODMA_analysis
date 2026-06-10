# The sound of sorrow: speech as a depression biomarker

[![CI](https://github.com/flipflop4/MODMA_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/flipflop4/MODMA_analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible re-analysis of the [MODMA Lanzhou 2015](https://modma.lzu.edu.cn/data/index/)
audio cohort (52 adults: 23 with major depressive disorder, 29 healthy
controls). The pipeline extracts acoustic features from spontaneous speech,
scores transcription consistency with Whisper, and asks whether the result
separates MDD from HC well enough to be useful as a screening signal.

---

## What the pipeline does

1. **Prepare audio** — unzip the Lanzhou archive, concatenate each subject's
   per-task WAVs into one file.
2. **Extract features** — 37 acoustic features per subject with `librosa`
   (pitch, spectral shape, ZCR, RMS, MFCC 1–13 means and SDs, speech rate,
   pausing).
3. **Speech intelligibility** — transcribe each WAV three times with Whisper
   (`tiny`), compute the mean normalized Levenshtein distance between
   transcriptions, and define `intelligibility = 1 − mean_distance`. Higher
   means more consistent decodings, which we treat as a proxy for clearer /
   less dysprosodic speech.
4. **Statistical analysis** — group comparisons (Welch's t or Mann-Whitney U
   chosen by Shapiro-Wilk, FDR-corrected), gender-stratified comparisons,
   Spearman correlations with PHQ-9, and PCA with the Kaiser eigenvalue > 1
   cutoff.
5. **Modeling** — Random Forest classifier (5-fold stratified CV) for MDD vs
   HC, compared to a demographics-only model and a trivial "PHQ-9 ≥ 10"
   baseline. The classifier is run two ways: a *leakage-free* pipeline (PCA,
   scaling, and imputation fit inside each CV fold) and a *naive* version that
   fits them on the full sample first, so the cost of leakage is measured
   rather than assumed. Plus a regression model predicting PHQ-9 totals.

## Headline findings

- **Group differences (H1).** 9 features survived Benjamini-Hochberg FDR
  correction. Effect sizes are signed (positive = higher in MDD). Largest
  effect on **MFCC 13 mean** (Cohen's d = **+1.20**, p<sub>FDR</sub> = 0.003) —
  higher in depressed speech — while the MFCC *standard deviations* (e.g. MFCC
  2/6/9/10/12/13 SD, all d ≈ −0.8 to −1.1) are *lower* in MDD, and **spectral
  bandwidth** is higher (d = +0.97). The picture is a shift toward
  higher-frequency energy with reduced timbral variation in depressed speech.
- **Correlation with PHQ-9 (H3).** Across the full sample, MFCC 13 correlates
  with PHQ-9 totals at ρ = 0.49 (p<sub>FDR</sub> = 0.005) — the only acoustic
  feature significant after correction, but a clean dose-response signal.
- **Speech intelligibility (H4).** Whisper-consistency scores were lower in
  MDD than HC (0.77 vs 0.94, Mann-Whitney U p = 0.008, signed r = −0.36,
  p<sub>FDR</sub> = 0.050), and correlated with PHQ-9 totals at ρ = −0.40
  (p = 0.003). The MDD vs HC difference was driven entirely by male subjects
  (0.67 vs 0.92, p = 0.004, signed r = −0.51); female subjects scored ~0.99 in
  both groups, suggesting the Whisper-consistency proxy saturates for clearer
  speakers.
- **Classification (H5).** Random Forest on 55 features (acoustic + PCs +
  demographics + intelligibility), 5-fold stratified CV. The **leakage-free**
  pipeline (PCA/scaling/imputation fit inside each fold) reaches accuracy
  73.1% ± 14.4%, **AUC 0.819**, sensitivity 0.52, specificity 0.90. The naive
  version that fits PCA on the full sample before CV scores **AUC 0.785** — so
  here the leakage was *not* inflating the headline; doing the cross-validation
  correctly left performance unchanged (nominally slightly higher), because the
  forest leans on the raw acoustic features that are identical in both
  pipelines and the leaked PCs were near-redundant. Both beat a
  demographics-only baseline (62%, AUC 0.74), but the trivial **PHQ-9 ≥ 10
  cutoff hits 98%** — unsurprising because group labels were assigned partly on
  the basis of clinical screening. The acoustic signal is real; whether it adds
  anything *over* cheap self-report on this cohort is unclear.
- **PHQ-9 regression.** R² = 0.16, MAE = 6.4 PHQ-9 points. Weak but non-zero
  dose-response.

Key figures (regenerated from `results/figures/`):

| | |
|---|---|
| ![ROC](results/figures/roc_curve.png) | ![Feature importances](results/figures/feature_importances.png) |
| ![PCA scatter](results/figures/pca_plot.png) | ![MFCC 13 by group](results/figures/mfcc_13_mean_by_group.png) |

## Repository layout

```
MODMA_analysis/
├── src/                  # importable package — all the real logic
│   ├── audio_prep.py     # unzip + per-subject WAV concatenation
│   ├── features.py       # librosa feature extraction + subject-info merge
│   ├── intelligibility.py# Whisper-based intelligibility scores
│   ├── stats.py          # group comparisons, correlations, PCA
│   ├── modeling.py       # Random Forest classifier + PHQ-9 regressor
│   └── plots.py          # shared matplotlib/seaborn helpers
├── scripts/              # CLI entry points wrapping src/
│   ├── prepare_audio.py
│   ├── extract_features.py
│   ├── run_intelligibility.py
│   └── run_analysis.py
├── notebooks/            # narrative wrappers around src/
│   ├── 01_feature_extraction.ipynb
│   └── 02_analysis_and_modeling.ipynb
├── data/
│   └── README.md         # how to obtain the raw audio + subject table
├── results/
│   ├── figures/          # PNGs (aggregate plots)
│   ├── tables/           # aggregate stats CSVs + classifier_summary.json
│   └── models/           # rf_mdd_classifier.joblib
├── tests/                # pytest tests: feature pipeline, stats, modeling
├── .github/workflows/    # CI: ruff lint + pytest on push / PR
├── pyproject.toml        # package metadata, deps, ruff + pytest config
├── requirements.txt      # pinned versions for exact reproduction
└── README.md             # you are here
```

## Reproducing from scratch

```bash
# 1. environment (editable install puts `src` on the path — no sys.path hacks)
python -m venv .venv && source .venv/bin/activate
pip install -e .            # core analysis (no torch)
pip install -e ".[whisper]" # add this only for the intelligibility step (pulls in torch)
# or, for the exact tested versions: pip install -r requirements.txt

# 2. obtain raw audio (see data/README.md), place zip at repo root, then:
python scripts/prepare_audio.py            # unzip + concatenate WAVs
python scripts/extract_features.py         # ~minutes
python scripts/run_intelligibility.py      # ~30–60 min on CPU (Whisper-tiny x3)
python scripts/run_analysis.py             # all stats + figures + model

# tests
pytest tests/
```

The subject-level CSVs (per-participant features, clinical scores, and
transcriptions) are **not** shipped in this repo — they are derived from
restricted MODMA data and are not ours to redistribute. You regenerate them
locally by running the pipeline above against the audio you obtain from MODMA.
Only aggregate outputs (summary tables, figures, the fitted model) are tracked.

## Caveats worth being honest about

- **Sample size.** 52 subjects is small for the number of features tested.
  Treat any individual feature finding as suggestive rather than definitive,
  and treat the gender-stratified results as exploratory.
- **Single cohort, single language.** All recordings are Mandarin from one
  site; generalization to other languages and clinical settings is unverified.
- **PCA-then-classify (addressed).** The original report derived the PCs on
  the full sample before cross-validation, which leaks held-out information
  into preprocessing. The headline classifier here instead wraps PCA, scaling,
  and imputation in an sklearn `Pipeline` fit inside each CV fold
  (`classify_mdd_pipeline` in `src/modeling.py`). The naive leaky variant is
  still computed for comparison: on this cohort the gap is within noise
  (AUC 0.785 leaky vs 0.819 honest), i.e. the leakage was not the source of the
  result. The PHQ-9 *regression* still uses the full-sample PCs as inputs and
  is reported only as a weak secondary result.
- **Intelligibility proxy.** Whisper-consistency conflates speech clarity with
  language-model uncertainty; treat it as a useful but noisy proxy.

## Responsible use — this is not a diagnostic tool

This is an educational re-analysis on a single, small, single-language research
cohort. **Nothing here should be used to screen, diagnose, triage, or make any
decision about a real person.** A few reasons that matter beyond the usual
"small sample" disclaimer:

- **Dignitary and downstream harms.** A model that claims to infer a mental-
  health condition from someone's voice invites serious harm if deployed:
  workplace or insurance screening, border and policing use, denial of services,
  or simply labelling a person from a recording they never consented to have
  analysed this way. Plausible-looking accuracy numbers (the 73–82% AUC here)
  are exactly what makes such misuse tempting and dangerous — they are far too
  unreliable for any individual decision, and the cost of a false label falls on
  the person, not the operator.
- **The signal may not be what it claims.** The strongest "feature" on this
  cohort is a trivial PHQ-9 cutoff (98%) — i.e. the labels largely encode the
  clinical screening used to assign them. The acoustic effects are real but
  modest, partly gender-confounded (the intelligibility effect is entirely
  male-driven), and partly an artefact of an English-trained Whisper model
  applied to Mandarin speech. None of this generalises to other languages,
  recording conditions, accents, or clinical contexts.
- **Consent and data governance.** The raw audio is identifiable clinical
  speech under the MODMA access terms; it is not redistributed here, and any
  use must respect the original consent and licensing. Voice is biometric data.

Speech-as-biomarker research can be genuinely valuable as *research* — for
understanding the disorder, not for automated judgement of individuals. Treat
this repository accordingly.

## License

MIT — see [LICENSE](LICENSE).

The raw audio dataset is governed by its own terms from the MODMA distributors
and is **not** redistributed here.

## Citation

Cai, H. et al. (2020). *MODMA dataset: a Multi-modal Open Dataset for
Mental-disorder Analysis.* Dataset access: https://modma.lzu.edu.cn/data/index/
