"""Random Forest classifier and PHQ-9 regressor with stratified cross-validation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5
N_ESTIMATORS = 100


@dataclass
class ClassifierResult:
    accuracy_mean: float
    accuracy_std: float
    auc: float
    sensitivity: float
    specificity: float
    confusion: np.ndarray
    classification_report: str
    roc_curve: tuple[np.ndarray, np.ndarray]
    feature_importances: pd.DataFrame
    fitted_model: RandomForestClassifier | Pipeline


def _prepare_xy(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str = "type",
    positive_label: str = "MDD",
) -> tuple[np.ndarray, np.ndarray, StandardScaler, list[str]]:
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols].copy()
    X = X.fillna(X.mean(numeric_only=True))
    y = (df[target_col] == positive_label).astype(int).to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler, feature_cols


def classify_mdd(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str = "type",
    positive_label: str = "MDD",
) -> ClassifierResult:
    """Cross-validated Random Forest classification."""
    X, y, _, feature_cols = _prepare_xy(df, feature_cols, target_col, positive_label)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)

    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = cross_val_predict(clf, X, y, cv=cv)

    fpr, tpr, _ = roc_curve(y, proba)
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel()

    clf.fit(X, y)
    importances = pd.DataFrame(
        {"feature": feature_cols, "importance": clf.feature_importances_}
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return ClassifierResult(
        accuracy_mean=float(scores.mean()),
        accuracy_std=float(scores.std()),
        auc=float(auc(fpr, tpr)),
        sensitivity=float(tp / (tp + fn)) if (tp + fn) else 0.0,
        specificity=float(tn / (tn + fp)) if (tn + fp) else 0.0,
        confusion=cm,
        classification_report=classification_report(y, pred, target_names=["HC", "MDD"]),
        roc_curve=(fpr, tpr),
        feature_importances=importances,
        fitted_model=clf,
    )


def _build_pipeline(
    passthrough_cols: list[str],
    pca_cols: list[str],
    n_pca: int,
) -> Pipeline:
    """Preprocessing + RF pipeline that is fit entirely inside each CV fold.

    Imputation, scaling, and PCA all live *inside* the pipeline, so when this is
    handed to ``cross_val_predict`` each transformer sees only the training fold.
    The PCA branch reproduces the original design (PCs derived from a subset of
    the acoustic features and appended as extra columns) but without the
    fit-on-the-full-sample leakage. ``passthrough_cols`` are imputed + scaled;
    the PCA branch additionally derives ``n_pca`` components from ``pca_cols``.
    """
    impute_scale = [
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler()),
    ]
    transformers = [("passthrough", Pipeline(impute_scale), passthrough_cols)]
    if pca_cols and n_pca > 0:
        transformers.append(
            (
                "pca",
                Pipeline(
                    impute_scale
                    + [("pca", PCA(n_components=n_pca, random_state=RANDOM_STATE))]
                ),
                pca_cols,
            )
        )
    pre = ColumnTransformer(transformers, remainder="drop")
    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("clf", clf)])


def classify_mdd_pipeline(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    pca_cols: Iterable[str] | None = None,
    n_pca: int = 0,
    target_col: str = "type",
    positive_label: str = "MDD",
) -> ClassifierResult:
    """Leakage-free counterpart to :func:`classify_mdd`.

    All preprocessing (mean imputation, standardization, and PCA) is wrapped in
    an sklearn ``Pipeline`` and fit within each cross-validation fold, so no
    information from held-out subjects reaches the transformers. ``feature_cols``
    are passed through (imputed + scaled); when ``pca_cols`` and ``n_pca`` are
    given, ``n_pca`` principal components are derived from those columns *inside*
    each fold and appended as extra features.
    """
    feature_cols = [c for c in feature_cols if c in df.columns]
    pca_cols = [c for c in (pca_cols or []) if c in df.columns]
    X = df[sorted(set(feature_cols) | set(pca_cols))].copy()
    y = (df[target_col] == positive_label).astype(int).to_numpy()

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    pipe = _build_pipeline(feature_cols, pca_cols, n_pca)

    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = cross_val_predict(pipe, X, y, cv=cv)

    fpr, tpr, _ = roc_curve(y, proba)
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel()

    pipe.fit(X, y)
    # Transformed feature order: passthrough cols first, then PCA components.
    transformed_names = list(feature_cols) + [f"PC{i + 1}" for i in range(n_pca if pca_cols else 0)]
    rf = pipe.named_steps["clf"]
    importances = pd.DataFrame(
        {"feature": transformed_names, "importance": rf.feature_importances_}
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return ClassifierResult(
        accuracy_mean=float(scores.mean()),
        accuracy_std=float(scores.std()),
        auc=float(auc(fpr, tpr)),
        sensitivity=float(tp / (tp + fn)) if (tp + fn) else 0.0,
        specificity=float(tn / (tn + fp)) if (tn + fp) else 0.0,
        confusion=cm,
        classification_report=classification_report(y, pred, target_names=["HC", "MDD"]),
        roc_curve=(fpr, tpr),
        feature_importances=importances,
        fitted_model=pipe,
    )


@dataclass
class RegressionResult:
    mse: float
    mae: float
    r2: float
    predictions: np.ndarray
    actual: np.ndarray
    fitted_model: RandomForestRegressor


def regress_phq9(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str = "PHQ-9",
) -> RegressionResult:
    """Cross-validated Random Forest regression onto PHQ-9 totals."""
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols].copy()
    X = X.fillna(X.mean(numeric_only=True))
    y = df[target_col].to_numpy()
    X_scaled = StandardScaler().fit_transform(X)
    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    # Stratify regression CV by the binary group, so each fold has both MDD and HC.
    strata = (df["type"] == "MDD").astype(int).to_numpy()
    folds = list(cv.split(X_scaled, strata))
    reg = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    preds = cross_val_predict(reg, X_scaled, y, cv=folds)
    reg.fit(X_scaled, y)
    return RegressionResult(
        mse=float(mean_squared_error(y, preds)),
        mae=float(mean_absolute_error(y, preds)),
        r2=float(r2_score(y, preds)),
        predictions=preds,
        actual=y,
        fitted_model=reg,
    )


def phq9_baseline(df: pd.DataFrame, cutoff: int = 10) -> dict[str, float]:
    """Trivial baseline: 'MDD iff PHQ-9 >= cutoff'."""
    y_true = (df["type"] == "MDD").astype(int).to_numpy()
    y_pred = (df["PHQ-9"] >= cutoff).astype(int).to_numpy()
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
    }


def save_model(clf: RandomForestClassifier | Pipeline, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, path)
