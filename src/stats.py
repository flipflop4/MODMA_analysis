"""Group comparisons, PCA, and correlations for the acoustic feature dataset."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Group comparison
# ---------------------------------------------------------------------------

@dataclass
class GroupComparison:
    feature: str
    test: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_type: str
    group_a_mean: float
    group_a_sd: float
    group_b_mean: float
    group_b_sd: float


def _cohens_d(a: pd.Series, b: pd.Series) -> float:
    """Signed Cohen's d. Positive => group ``a`` has the larger mean."""
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled else 0.0


def compare_two_groups(a: pd.Series, b: pd.Series, feature: str) -> GroupComparison:
    """Welch's t-test if both groups pass Shapiro–Wilk, else Mann-Whitney U.

    Effect sizes are *signed* with respect to group ``a``: a positive value
    means group ``a`` tends to score higher than group ``b`` on this feature.
    """
    a = a.dropna()
    b = b.dropna()
    _, p_a = sps.shapiro(a)
    _, p_b = sps.shapiro(b)
    if p_a > 0.05 and p_b > 0.05:
        stat, p = sps.ttest_ind(a, b, equal_var=False)
        return GroupComparison(
            feature=feature,
            test="Welch's t",
            statistic=float(stat),
            p_value=float(p),
            effect_size=_cohens_d(a, b),
            effect_size_type="Cohen's d",
            group_a_mean=float(a.mean()), group_a_sd=float(a.std()),
            group_b_mean=float(b.mean()), group_b_sd=float(b.std()),
        )
    stat, p = sps.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    # Signed rank-biserial correlation. ``stat`` is U for group ``a``, so
    # U / (n1 * n2) is P(a > b); r = 2 * P(a > b) - 1 is positive when group
    # ``a`` is stochastically larger, matching the sign convention of Cohen's d.
    r = (2 * float(stat)) / (n1 * n2) - 1
    return GroupComparison(
        feature=feature,
        test="Mann-Whitney U",
        statistic=float(stat),
        p_value=float(p),
        effect_size=r,
        effect_size_type="rank-biserial r",
        group_a_mean=float(a.mean()), group_a_sd=float(a.std()),
        group_b_mean=float(b.mean()), group_b_sd=float(b.std()),
    )


def compare_groups(
    df: pd.DataFrame,
    features: Iterable[str],
    group_col: str = "type",
    group_a: str = "MDD",
    group_b: str = "HC",
    fdr: bool = True,
) -> pd.DataFrame:
    """Per-feature two-group comparison with optional Benjamini-Hochberg correction."""
    rows: list[dict] = []
    for feature in features:
        a = df.loc[df[group_col] == group_a, feature]
        b = df.loc[df[group_col] == group_b, feature]
        if len(a.dropna()) < 3 or len(b.dropna()) < 3:
            continue
        res = compare_two_groups(a, b, feature)
        rows.append({
            "feature": res.feature,
            f"{group_a}_mean": res.group_a_mean,
            f"{group_a}_sd": res.group_a_sd,
            f"{group_b}_mean": res.group_b_mean,
            f"{group_b}_sd": res.group_b_sd,
            "test": res.test,
            "statistic": res.statistic,
            "p_value": res.p_value,
            "effect_size": res.effect_size,
            "effect_size_type": res.effect_size_type,
        })
    out = pd.DataFrame(rows)
    if fdr and len(out):
        _, corrected, _, _ = multipletests(out["p_value"], alpha=0.05, method="fdr_bh")
        out["p_fdr"] = corrected
        out["significant_fdr"] = corrected < 0.05
    return out.sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Correlations with continuous outcome
# ---------------------------------------------------------------------------

def correlate_features(
    df: pd.DataFrame,
    features: Iterable[str],
    outcome: str = "PHQ-9",
    use_spearman_unless_normal: bool = True,
) -> pd.DataFrame:
    """Pearson if both variables are normal; otherwise Spearman."""
    rows: list[dict] = []
    y = df[outcome].dropna()
    _, py = sps.shapiro(y) if len(y) >= 3 else (None, 0.0)
    y_normal = py > 0.05
    for feature in features:
        x = df[feature].dropna()
        if len(x) < 3:
            continue
        _, px = sps.shapiro(x)
        x_normal = px > 0.05
        if x_normal and y_normal and not use_spearman_unless_normal:
            r, p = sps.pearsonr(df[feature], df[outcome])
            test = "Pearson"
        elif x_normal and y_normal:
            r, p = sps.pearsonr(df[feature], df[outcome])
            test = "Pearson"
        else:
            r, p = sps.spearmanr(df[feature], df[outcome], nan_policy="omit")
            test = "Spearman"
        rows.append({"feature": feature, "test": test, "r": float(r), "p_value": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        _, corrected, _, _ = multipletests(out["p_value"], alpha=0.05, method="fdr_bh")
        out["p_fdr"] = corrected
        out["significant_fdr"] = corrected < 0.05
    return out.sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

@dataclass
class PCAResult:
    components: np.ndarray            # (n_samples, n_components_keep)
    loadings: pd.DataFrame            # (features, n_components_keep)
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_variance: np.ndarray
    n_components_kept: int
    feature_columns: list[str]


def run_pca(df: pd.DataFrame, feature_cols: Iterable[str]) -> PCAResult:
    """Run PCA on standardized features. Keeps components with eigenvalue > 1 (Kaiser)."""
    feature_cols = list(feature_cols)
    X = df[feature_cols].fillna(df[feature_cols].mean())
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA()
    components = pca.fit_transform(X_scaled)
    n_keep = int(np.sum(pca.explained_variance_ > 1))
    loadings = pd.DataFrame(
        pca.components_[:n_keep].T,
        index=feature_cols,
        columns=[f"PC{i + 1}" for i in range(n_keep)],
    )
    return PCAResult(
        components=components[:, :n_keep],
        loadings=loadings,
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        cumulative_variance=np.cumsum(pca.explained_variance_ratio_),
        n_components_kept=n_keep,
        feature_columns=feature_cols,
    )


def top_loadings(pca_result: PCAResult, top_n: int = 5) -> dict[str, list[tuple[str, float]]]:
    """For each kept PC, return the ``top_n`` features by absolute loading."""
    out: dict[str, list[tuple[str, float]]] = {}
    for pc in pca_result.loadings.columns:
        col = pca_result.loadings[pc]
        idx = col.abs().nlargest(top_n).index
        out[pc] = [(feat, float(col[feat])) for feat in idx]
    return out


def save_pca_artifacts(pca_result: PCAResult, output_dir: Path | str) -> None:
    """Persist the kept PCs (CSV) and their top-loading summary (JSON)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pcs = pd.DataFrame(
        pca_result.components,
        columns=[f"PC{i + 1}" for i in range(pca_result.n_components_kept)],
    )
    pcs.to_csv(output_dir / "pca_results.csv", index=False)
    payload = {
        "explained_variance_ratio": pca_result.explained_variance_ratio.tolist(),
        "cumulative_variance": pca_result.cumulative_variance.tolist(),
        "n_components_kept": pca_result.n_components_kept,
        "top_features": {pc: tl for pc, tl in top_loadings(pca_result).items()},
        "all_loadings": pca_result.loadings.to_dict(),
    }
    with open(output_dir / "pca_loadings.json", "w") as f:
        json.dump(payload, f, indent=2)
