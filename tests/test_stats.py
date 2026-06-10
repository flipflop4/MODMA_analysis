"""Tests for the group-comparison and correlation statistics in ``src.stats``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stats import compare_groups, compare_two_groups, correlate_features, run_pca


def test_welch_selected_for_normal_data_with_signed_d() -> None:
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(5, 1, 40))  # higher group
    b = pd.Series(rng.normal(2, 1, 40))
    res = compare_two_groups(a, b, "feat")
    assert res.test == "Welch's t"
    assert res.effect_size_type == "Cohen's d"
    # group a has the larger mean -> positive d
    assert res.effect_size > 0
    # flipping the arguments flips the sign
    assert compare_two_groups(b, a, "feat").effect_size == pytest.approx(-res.effect_size, rel=1e-6)


def test_mannwhitney_selected_for_nonnormal_data() -> None:
    a = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 500])  # outlier -> non-normal
    b = pd.Series([2, 3, 4, 5, 6, 7, 8, 9, 10, 1000])
    res = compare_two_groups(a, b, "feat")
    assert res.test == "Mann-Whitney U"
    assert res.effect_size_type == "rank-biserial r"
    assert -1.0 <= res.effect_size <= 1.0


def test_rank_biserial_extremes_are_signed() -> None:
    # bimodal (non-normal) but fully separated: every a < every b -> r = -1
    a = pd.Series([1, 1, 1, 1, 1, 10, 10, 10, 10, 10])
    b = pd.Series([100, 100, 100, 100, 100, 200, 200, 200, 200, 200])
    res = compare_two_groups(a, b, "feat")
    assert res.test == "Mann-Whitney U"
    assert res.effect_size == pytest.approx(-1.0)
    # swapping the groups flips it to +1
    assert compare_two_groups(b, a, "feat").effect_size == pytest.approx(1.0)


def test_compare_groups_adds_fdr_columns_and_sorts() -> None:
    rng = np.random.default_rng(1)
    n = 25
    df = pd.DataFrame(
        {
            "type": ["MDD"] * n + ["HC"] * n,
            # real difference
            "signal": np.r_[rng.normal(3, 1, n), rng.normal(0, 1, n)],
            # pure noise
            "noise": rng.normal(0, 1, 2 * n),
        }
    )
    out = compare_groups(df, ["signal", "noise"], group_col="type")
    assert {"p_fdr", "significant_fdr"}.issubset(out.columns)
    # sorted ascending by raw p-value
    assert out["p_value"].is_monotonic_increasing
    # the genuine signal is significant; the noise feature is not
    sig = dict(zip(out["feature"], out["significant_fdr"], strict=True))
    assert sig["signal"]
    assert not sig["noise"]


def test_correlate_features_reports_fdr_and_spearman() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 60)
    df = pd.DataFrame({"PHQ-9": x * 2 + rng.normal(0, 0.5, 60), "feat": x})
    out = correlate_features(df, ["feat"], outcome="PHQ-9")
    assert {"r", "p_value", "p_fdr", "significant_fdr"}.issubset(out.columns)
    assert out.loc[0, "r"] > 0.8  # strong positive association recovered


def test_run_pca_keeps_kaiser_components() -> None:
    rng = np.random.default_rng(3)
    cols = [f"f{i}" for i in range(6)]
    df = pd.DataFrame(rng.normal(0, 1, (40, 6)), columns=cols)
    res = run_pca(df, cols)
    assert res.n_components_kept >= 1
    assert res.components.shape == (40, res.n_components_kept)
    assert res.loadings.shape == (6, res.n_components_kept)
