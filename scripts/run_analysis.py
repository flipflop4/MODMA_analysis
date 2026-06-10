#!/usr/bin/env python
"""Run group comparisons, PCA, classification, and regression on the merged dataset.

Outputs (under results/):
    tables/group_comparisons.csv
    tables/gender_stratified_results.csv
    tables/correlations_phq9.csv
    tables/pca_results.csv
    tables/pca_loadings.json
    tables/intelligibility_results.csv
    tables/classifier_summary.json
    tables/feature_importances.csv
    figures/*.png
    models/rf_mdd_classifier.joblib
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import ACOUSTIC_FEATURE_COLUMNS, acoustic_columns, acoustic_mean_columns
from src.modeling import (
    classify_mdd,
    classify_mdd_pipeline,
    phq9_baseline,
    regress_phq9,
    save_model,
)
from src.plots import (
    confusion_matrix_plot,
    correlation_heatmap,
    feature_importance_plot,
    pca_scatter,
    pca_scree,
    phq9_prediction_plot,
    roc_curve_plot,
    setup_style,
    violin_by_group,
)
from src.stats import (
    compare_groups,
    correlate_features,
    run_pca,
    save_pca_artifacts,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "results" / "all_acoustic_features_with_intelligibility.csv",
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    setup_style()

    if not args.features.exists():
        sys.exit(f"Missing input: {args.features}. Run feature + intelligibility scripts first.")

    df = pd.read_csv(args.features)

    tables_dir = args.results_dir / "tables"
    figures_dir = args.results_dir / "figures"
    models_dir = args.results_dir / "models"
    for d in (tables_dir, figures_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    summary_features = acoustic_mean_columns()
    summary_features = [c for c in summary_features if c in df.columns]
    full_features = acoustic_columns(df, ACOUSTIC_FEATURE_COLUMNS)
    if "speech_intelligibility" in df.columns:
        full_features = full_features + ["speech_intelligibility"]

    # ----- Group comparisons ----------------------------------------------
    cmp_df = compare_groups(df, full_features, group_col="type")
    cmp_df.to_csv(tables_dir / "group_comparisons.csv", index=False)
    logging.info("Significant features (FDR): %d", int(cmp_df.get("significant_fdr", pd.Series(dtype=bool)).sum()))

    # Gender-stratified
    rows: list[pd.DataFrame] = []
    for gender, label in [("M", "Male"), ("F", "Female")]:
        sub = df[df["gender"] == gender]
        sub_cmp = compare_groups(sub, full_features, group_col="type")
        sub_cmp.insert(0, "gender", label)
        rows.append(sub_cmp)
    pd.concat(rows, ignore_index=True).to_csv(tables_dir / "gender_stratified_results.csv", index=False)

    # ----- Correlations with PHQ-9 ----------------------------------------
    corr_df = correlate_features(df, summary_features, outcome="PHQ-9")
    corr_df.to_csv(tables_dir / "correlations_phq9.csv", index=False)

    # ----- PCA -------------------------------------------------------------
    pca_inputs = [c for c in summary_features if c not in {"pitch_min", "pitch_max"}]
    pca_result = run_pca(df, pca_inputs)
    save_pca_artifacts(pca_result, tables_dir)
    pca_scree(pca_result.explained_variance_ratio, pca_result.n_components_kept,
              figures_dir / "pca_scree_plot.png")
    pca_scatter(pca_result.components, df, figures_dir / "pca_plot.png",
                pca_result.explained_variance_ratio)

    # ----- Visualizations --------------------------------------------------
    correlation_heatmap(df, summary_features, figures_dir / "correlation_heatmap.png")
    for feat in ["pitch_mean", "speech_rate", "rms_mean",
                 "spec_centroid_mean", "zcr_mean",
                 "mfcc_13_mean", "speech_intelligibility"]:
        if feat in df.columns:
            violin_by_group(df, feat, figures_dir / f"{feat}_by_group.png")

    # ----- Classification: acoustic + demographics ------------------------
    df_model = df.copy()
    df_model["gender_numeric"] = (df_model["gender"] == "F").astype(int)
    demographic_cols = [c for c in ("age", "gender_numeric", "education_years") if c in df_model.columns]

    # Add PCs as features
    for i in range(pca_result.n_components_kept):
        df_model[f"PC{i + 1}"] = pca_result.components[:, i]
    pc_cols = [f"PC{i + 1}" for i in range(pca_result.n_components_kept)]

    full_model_features = full_features + pc_cols + demographic_cols

    # Naive ("leaky") model: PCs and the scaler are fit on the full sample
    # *before* cross-validation, so held-out subjects leak into preprocessing.
    # This reproduces the original methodology and gives the optimistic number.
    leaky_result = classify_mdd(df_model, full_model_features)

    # Honest model: identical feature design, but imputation, scaling, and PCA
    # are wrapped in a Pipeline and fit inside each CV fold (no leakage). The
    # gap between the two is the cost of doing the cross-validation correctly.
    raw_model_features = full_features + demographic_cols
    honest_result = classify_mdd_pipeline(
        df_model,
        feature_cols=raw_model_features,
        pca_cols=pca_inputs,
        n_pca=pca_result.n_components_kept,
    )

    demo_result = classify_mdd(df_model, demographic_cols)
    baseline = phq9_baseline(df_model)

    def _model_summary(result, n_features: int) -> dict:
        return {
            "n_features": n_features,
            "accuracy_mean": result.accuracy_mean,
            "accuracy_std": result.accuracy_std,
            "auc": result.auc,
            "sensitivity": result.sensitivity,
            "specificity": result.specificity,
        }

    summary = {
        "n_total": int(len(df_model)),
        "n_mdd": int((df_model["type"] == "MDD").sum()),
        "n_hc": int((df_model["type"] == "HC").sum()),
        "full_model_honest": _model_summary(honest_result, len(raw_model_features) + len(pc_cols)),
        "full_model_leaky": _model_summary(leaky_result, len(full_model_features)),
        "leakage_delta_auc": round(leaky_result.auc - honest_result.auc, 4),
        "demographics_only": _model_summary(demo_result, len(demographic_cols)),
        "phq9_baseline_cutoff10": baseline,
    }

    # The honest pipeline is the legitimate, shippable model.
    honest_result.feature_importances.to_csv(tables_dir / "feature_importances.csv", index=False)
    save_model(honest_result.fitted_model, models_dir / "rf_mdd_classifier.joblib")

    # Plots use the honest model; the leaky ROC is overlaid to make the gap visible.
    roc_curve_plot(
        honest_result.roc_curve[0], honest_result.roc_curve[1], honest_result.auc,
        figures_dir / "roc_curve.png",
        extra_curves=[
            ("Leaky (PCA before CV)", leaky_result.roc_curve[0], leaky_result.roc_curve[1], leaky_result.auc),
            ("Demographics only", demo_result.roc_curve[0], demo_result.roc_curve[1], demo_result.auc),
        ],
    )
    confusion_matrix_plot(honest_result.confusion, figures_dir / "confusion_matrix.png")
    feature_importance_plot(honest_result.feature_importances, top_n=10,
                            output_path=figures_dir / "feature_importances.png")

    # PHQ-9 regression
    reg_result = regress_phq9(df_model, full_model_features)
    summary["phq9_regression"] = {"mse": reg_result.mse, "mae": reg_result.mae, "r2": reg_result.r2}
    phq9_prediction_plot(reg_result.actual, reg_result.predictions, reg_result.r2,
                         figures_dir / "phq9_prediction.png")

    # Intelligibility table
    if "speech_intelligibility" in df.columns:
        intel = df.dropna(subset=["speech_intelligibility"])
        intel_rows = []
        for label, mask in [
            ("All MDD", intel["type"] == "MDD"),
            ("All HC", intel["type"] == "HC"),
            ("Female MDD", (intel["type"] == "MDD") & (intel["gender"] == "F")),
            ("Female HC", (intel["type"] == "HC") & (intel["gender"] == "F")),
            ("Male MDD", (intel["type"] == "MDD") & (intel["gender"] == "M")),
            ("Male HC", (intel["type"] == "HC") & (intel["gender"] == "M")),
        ]:
            values = intel.loc[mask, "speech_intelligibility"]
            intel_rows.append({
                "group": label,
                "n": int(len(values)),
                "mean": float(values.mean()) if len(values) else np.nan,
                "sd": float(values.std()) if len(values) else np.nan,
            })
        pd.DataFrame(intel_rows).to_csv(tables_dir / "intelligibility_results.csv", index=False)

    with open(tables_dir / "classifier_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
