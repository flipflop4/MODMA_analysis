"""Consistent matplotlib/seaborn plots used by notebooks and CLI scripts."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

GROUP_PALETTE = {"MDD": "#d62728", "HC": "#1f77b4"}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["savefig.bbox"] = "tight"


def violin_by_group(
    df: pd.DataFrame, feature: str, output_path: Path | str, group_col: str = "type"
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.violinplot(
        data=df, x=group_col, y=feature, hue=group_col, ax=ax,
        palette=GROUP_PALETTE, inner="quartile", legend=False,
    )
    sns.stripplot(data=df, x=group_col, y=feature, ax=ax, color="black", alpha=0.4, size=3)
    ax.set_title(f"{feature} by group")
    fig.savefig(output_path)
    plt.close(fig)


def correlation_heatmap(df: pd.DataFrame, features: Iterable[str], output_path: Path | str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[list(features)].corr()
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Acoustic feature correlations")
    fig.savefig(output_path)
    plt.close(fig)


def pca_scree(explained_variance_ratio: np.ndarray, n_kept: int, output_path: Path | str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(1, len(explained_variance_ratio) + 1)
    ax.bar(x, explained_variance_ratio, alpha=0.6, label="per component")
    ax.step(x, np.cumsum(explained_variance_ratio), where="mid", color="red", label="cumulative")
    ax.axvline(n_kept + 0.5, color="black", linestyle="--", alpha=0.5, label=f"Kaiser cutoff (k={n_kept})")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance")
    ax.set_title("PCA scree plot")
    ax.legend()
    fig.savefig(output_path)
    plt.close(fig)


def pca_scatter(
    components: np.ndarray,
    df: pd.DataFrame,
    output_path: Path | str,
    explained: np.ndarray,
    group_col: str = "type",
    gender_col: str = "gender",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    marker_map = {"M": "o", "F": "^"}
    for group in df[group_col].unique():
        for gender in df[gender_col].unique():
            mask = (df[group_col] == group) & (df[gender_col] == gender)
            if not mask.any():
                continue
            ax.scatter(
                components[mask.to_numpy(), 0],
                components[mask.to_numpy(), 1],
                c=GROUP_PALETTE.get(group, "gray"),
                marker=marker_map.get(gender, "s"),
                edgecolor="white",
                s=80,
                alpha=0.8,
                label=f"{group}, {gender}",
            )
    ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
    ax.set_title("PCA: first two principal components")
    ax.legend(loc="best", frameon=True)
    fig.savefig(output_path)
    plt.close(fig)


def roc_curve_plot(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc_value: float,
    output_path: Path | str,
    extra_curves: list[tuple[str, np.ndarray, np.ndarray, float]] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"Acoustic model (AUC = {auc_value:.3f})")
    if extra_curves:
        for label, ex_fpr, ex_tpr, ex_auc in extra_curves:
            ax.plot(ex_fpr, ex_tpr, lw=2, label=f"{label} (AUC = {ex_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    fig.savefig(output_path)
    plt.close(fig)


def confusion_matrix_plot(cm: np.ndarray, output_path: Path | str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["HC", "MDD"],
        yticklabels=["HC", "MDD"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    fig.savefig(output_path)
    plt.close(fig)


def feature_importance_plot(importances: pd.DataFrame, top_n: int, output_path: Path | str) -> None:
    top = importances.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    ax.barh(top["feature"], top["importance"], color="#4c72b0")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} features (Random Forest)")
    fig.savefig(output_path)
    plt.close(fig)


def phq9_prediction_plot(actual: np.ndarray, predicted: np.ndarray, r2: float, output_path: Path | str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(actual, predicted, alpha=0.7, color="#4c72b0")
    lim = max(actual.max(), predicted.max(), 27)
    ax.plot([0, lim], [0, lim], "r--", alpha=0.6, label="Perfect prediction")
    ax.set_xlabel("Actual PHQ-9 score")
    ax.set_ylabel("Predicted PHQ-9 score")
    ax.set_title(f"PHQ-9 prediction (R² = {r2:.2f})")
    ax.legend()
    fig.savefig(output_path)
    plt.close(fig)
