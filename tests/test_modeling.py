"""Tests for the classifiers in ``src.modeling``.

Focus on the leakage-free pipeline: it should run end-to-end on synthetic data,
recover signal it is given, and expose a fitted sklearn ``Pipeline`` whose
feature-importance table lines up with the transformed feature space.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.modeling import classify_mdd, classify_mdd_pipeline, phq9_baseline


def _synthetic_cohort(n_per_group: int = 30, seed: int = 0) -> pd.DataFrame:
    """Two separable groups plus a few correlated 'acoustic' features."""
    rng = np.random.default_rng(seed)
    mdd = rng.normal(2.0, 1.0, (n_per_group, 4))
    hc = rng.normal(-2.0, 1.0, (n_per_group, 4))
    X = np.vstack([mdd, hc])
    df = pd.DataFrame(X, columns=[f"feat{i}" for i in range(4)])
    df["type"] = ["MDD"] * n_per_group + ["HC"] * n_per_group
    return df


def test_pipeline_recovers_separable_signal() -> None:
    df = _synthetic_cohort()
    feats = [f"feat{i}" for i in range(4)]
    res = classify_mdd_pipeline(df, feature_cols=feats)
    # well-separated classes -> strong AUC and accuracy
    assert res.auc > 0.9
    assert res.accuracy_mean > 0.8
    assert isinstance(res.fitted_model, Pipeline)


def test_pipeline_is_leakage_free_construction() -> None:
    """The fitted estimator must carry preprocessing, so transforms are
    re-fit per fold rather than once on the full sample."""
    df = _synthetic_cohort()
    feats = [f"feat{i}" for i in range(4)]
    res = classify_mdd_pipeline(df, feature_cols=feats, pca_cols=feats, n_pca=2)
    pipe = res.fitted_model
    assert isinstance(pipe, Pipeline)
    assert "pre" in pipe.named_steps  # ColumnTransformer with impute/scale/pca
    # importances cover passthrough features + the 2 PCA components
    assert len(res.feature_importances) == len(feats) + 2
    assert {"PC1", "PC2"}.issubset(set(res.feature_importances["feature"]))


def test_pipeline_matches_result_contract_of_naive_classifier() -> None:
    df = _synthetic_cohort()
    feats = [f"feat{i}" for i in range(4)]
    naive = classify_mdd(df, feats)
    honest = classify_mdd_pipeline(df, feature_cols=feats)
    for res in (naive, honest):
        assert 0.0 <= res.sensitivity <= 1.0
        assert 0.0 <= res.specificity <= 1.0
        assert res.confusion.shape == (2, 2)
        assert len(res.roc_curve) == 2


def test_phq9_baseline_perfect_separation() -> None:
    df = pd.DataFrame(
        {
            "type": ["MDD", "MDD", "HC", "HC"],
            "PHQ-9": [15, 20, 2, 5],
        }
    )
    out = phq9_baseline(df, cutoff=10)
    assert out["accuracy"] == 1.0
    assert out["sensitivity"] == 1.0
    assert out["specificity"] == 1.0
