"""Model training and evaluation pipeline.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Author / Role: Senior ML Engineer & Academic Mentor

Usage:
    python -m model.train_model

This script:
1. Loads and normalizes real crop and fertilizer datasets.
2. Applies strict 80/20 stratified train/test split.
3. Preprocesses data via training-only quantile discretization and categorical encoding.
4. Trains Hidden Naive Bayes (Jiang et al., 2009) from scratch.
5. Trains baseline Categorical Naive Bayes on identical discretized representations.
6. Computes empirical metrics (accuracy, macro/weighted precision/recall/F1, confusion matrices).
7. For the fertilizer dataset, conducts Stratified K-Fold CV and logs warnings on small sample sizes.
8. Serializes trained models, preprocessors, evaluation reports, and visualization artifacts.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB
import joblib

from evaluation.confusion_matrix import plot_and_save_confusion_matrix
from evaluation.metrics import compute_classification_metrics
from model.hidden_naive_bayes import HiddenNaiveBayes
from model.preprocessing import TabularPreprocessor
from scripts.verify_datasets import normalize_crop_columns, normalize_fertilizer_columns

# Deterministic seed for reproducible academic experimentation
RANDOM_SEED = 42


def train_and_evaluate_crop_model(base_dir: str) -> dict:
    """Trains and evaluates Hidden Naive Bayes vs Naive Bayes baseline on Crop Recommendation dataset."""
    print("\n" + "=" * 70)
    print("TRAINING: CROP RECOMMENDATION MODEL")
    print("=" * 70)

    dataset_path = os.path.join(base_dir, "dataset", "crop_recommendation.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Crop dataset not found at: {dataset_path}")

    raw_df = pd.read_csv(dataset_path)
    df = normalize_crop_columns(raw_df)

    numeric_features = ["n", "p", "k", "temperature", "humidity", "ph", "rainfall"]
    target_col = "crop"

    # Stratified 80/20 split
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df[target_col]
    )

    print(f"Data split: {len(train_df)} train samples, {len(test_df)} test samples (22 balanced classes)")

    # Preprocessor (fit on train only)
    preprocessor = TabularPreprocessor(
        numeric_features=numeric_features,
        n_bins=5
    )
    preprocessor.fit(train_df, train_df[target_col])

    X_train = preprocessor.transform(train_df)
    y_train = preprocessor.transform_target(train_df[target_col])
    X_test = preprocessor.transform(test_df)
    y_test = preprocessor.transform_target(test_df[target_col])

    cardinalities = preprocessor.get_feature_cardinalities()
    class_names = preprocessor.classes_

    # 1. Train Hidden Naive Bayes
    print("Fitting Hidden Naive Bayes (from scratch)...")
    hnb_model = HiddenNaiveBayes(random_state=RANDOM_SEED)
    hnb_model.fit(X_train, y_train, cardinalities=cardinalities)

    y_pred_hnb = hnb_model.predict(X_test)

    # 2. Train Baseline Categorical Naive Bayes on identical representation
    print("Fitting baseline Categorical Naive Bayes (alpha=1.0)...")
    # min_categories ensures scikit-learn knows full domain for each feature
    nb_baseline = CategoricalNB(alpha=1.0, min_categories=cardinalities)
    nb_baseline.fit(X_train, y_train)
    y_pred_nb = nb_baseline.predict(X_test)

    # Evaluation
    hnb_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=y_pred_hnb,
        class_names=class_names,
        dataset_name="Crop Recommendation",
        model_name="Hidden Naive Bayes (HNB)",
        train_count=len(train_df),
        test_count=len(test_df)
    )

    nb_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=y_pred_nb,
        class_names=class_names,
        dataset_name="Crop Recommendation",
        model_name="Baseline Categorical Naive Bayes (NB)",
        train_count=len(train_df),
        test_count=len(test_df)
    )

    print(f"HNB Accuracy: {hnb_metrics['overall_metrics']['accuracy'] * 100:.2f}% | Macro F1: {hnb_metrics['overall_metrics']['macro_f1']:.4f}")
    print(f"NB  Accuracy: {nb_metrics['overall_metrics']['accuracy'] * 100:.2f}% | Macro F1: {nb_metrics['overall_metrics']['macro_f1']:.4f}")

    # Plot Confusion Matrix
    cm_path = os.path.join(base_dir, "static", "images", "confusion_matrix_crop.png")
    plot_and_save_confusion_matrix(
        cm=np.array(hnb_metrics["confusion_matrix"]),
        class_names=class_names,
        output_path=cm_path,
        title="HNB Crop Recommendation Confusion Matrix (Test Set)"
    )

    # Save artifacts
    saved_dir = os.path.join(base_dir, "model", "saved_models")
    os.makedirs(saved_dir, exist_ok=True)

    hnb_model.save(os.path.join(saved_dir, "crop_hnb_model.joblib"))
    joblib.dump(preprocessor, os.path.join(saved_dir, "crop_preprocessor.joblib"))
    joblib.dump(nb_baseline, os.path.join(saved_dir, "crop_nb_baseline.joblib"))

    return {
        "hnb": hnb_metrics,
        "nb_baseline": nb_metrics
    }


def train_and_evaluate_fertilizer_model(base_dir: str) -> dict:
    """Trains and evaluates Hidden Naive Bayes vs Naive Bayes baseline on Fertilizer Recommendation dataset."""
    print("\n" + "=" * 70)
    print("TRAINING: FERTILIZER RECOMMENDATION MODEL")
    print("=" * 70)

    dataset_path = os.path.join(base_dir, "dataset", "fertilizer_recommendation.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Fertilizer dataset not found at: {dataset_path}")

    raw_df = pd.read_csv(dataset_path)
    df = normalize_fertilizer_columns(raw_df)

    numeric_features = ["temperature", "humidity", "moisture", "n", "k", "p"]
    categorical_features = ["soil_type", "crop_type"]
    target_col = "fertilizer_name"

    # Stratified 80/20 split
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df[target_col]
    )

    print(f"Data split: {len(train_df)} train samples, {len(test_df)} test samples (7 classes)")
    print(f"Academic Warning: Small dataset size (N={len(df)}). Evaluating with held-out split & Stratified K-Fold CV.")

    # Conservative binning (3 quantile bins) to avoid high sparsity given 79 train samples
    preprocessor = TabularPreprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        n_bins=3
    )
    preprocessor.fit(train_df, train_df[target_col])

    X_train = preprocessor.transform(train_df)
    y_train = preprocessor.transform_target(train_df[target_col])
    X_test = preprocessor.transform(test_df)
    y_test = preprocessor.transform_target(test_df[target_col])

    cardinalities = preprocessor.get_feature_cardinalities()
    class_names = preprocessor.classes_

    # 1. Train Hidden Naive Bayes
    print("Fitting Hidden Naive Bayes (from scratch)...")
    hnb_model = HiddenNaiveBayes(random_state=RANDOM_SEED)
    hnb_model.fit(X_train, y_train, cardinalities=cardinalities)

    y_pred_hnb = hnb_model.predict(X_test)

    # 2. Baseline CategoricalNB
    print("Fitting baseline Categorical Naive Bayes...")
    nb_baseline = CategoricalNB(alpha=1.0, min_categories=cardinalities)
    nb_baseline.fit(X_train, y_train)
    y_pred_nb = nb_baseline.predict(X_test)

    # Held-out metrics
    hnb_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=y_pred_hnb,
        class_names=class_names,
        dataset_name="Fertilizer Recommendation",
        model_name="Hidden Naive Bayes (HNB)",
        train_count=len(train_df),
        test_count=len(test_df)
    )

    nb_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=y_pred_nb,
        class_names=class_names,
        dataset_name="Fertilizer Recommendation",
        model_name="Baseline Categorical Naive Bayes (NB)",
        train_count=len(train_df),
        test_count=len(test_df)
    )

    # 3. Stratified 5-Fold Cross Validation on Fertilizer Data
    print("Conducting 5-Fold Stratified Cross-Validation on complete fertilizer dataset...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scores_hnb = []
    cv_scores_nb = []

    # Full preprocessor fit only on each fold's train data to avoid leakage
    y_full = df[target_col].map({cls: idx for idx, cls in enumerate(sorted(df[target_col].unique()))}).to_numpy()

    for fold_idx, (cv_train_idx, cv_val_idx) in enumerate(skf.split(df, y_full)):
        fold_train_df = df.iloc[cv_train_idx]
        fold_val_df = df.iloc[cv_val_idx]

        fold_prep = TabularPreprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            n_bins=3
        )
        fold_prep.fit(fold_train_df, fold_train_df[target_col])

        X_f_train = fold_prep.transform(fold_train_df)
        y_f_train = fold_prep.transform_target(fold_train_df[target_col])
        X_f_val = fold_prep.transform(fold_val_df)
        y_f_val = fold_prep.transform_target(fold_val_df[target_col])

        cards = fold_prep.get_feature_cardinalities()

        hnb_f = HiddenNaiveBayes(random_state=RANDOM_SEED)
        hnb_f.fit(X_f_train, y_f_train, cardinalities=cards)
        score_hnb = float(np.mean(hnb_f.predict(X_f_val) == y_f_val))
        cv_scores_hnb.append(score_hnb)

        nb_f = CategoricalNB(alpha=1.0, min_categories=cards)
        nb_f.fit(X_f_train, y_f_train)
        score_nb = float(np.mean(nb_f.predict(X_f_val) == y_f_val))
        cv_scores_nb.append(score_nb)

    cv_summary = {
        "k_folds": 5,
        "hnb_fold_accuracies": [round(s, 4) for s in cv_scores_hnb],
        "hnb_mean_accuracy": round(float(np.mean(cv_scores_hnb)), 4),
        "hnb_std_accuracy": round(float(np.std(cv_scores_hnb)), 4),
        "nb_fold_accuracies": [round(s, 4) for s in cv_scores_nb],
        "nb_mean_accuracy": round(float(np.mean(cv_scores_nb)), 4),
        "nb_std_accuracy": round(float(np.std(cv_scores_nb)), 4),
        "statistical_caution": "High fold variance due to rare classes (7 samples per class for '17-17-17' and '10-26-26')."
    }

    print(f"HNB Test Accuracy: {hnb_metrics['overall_metrics']['accuracy'] * 100:.2f}% | 5-Fold Mean: {cv_summary['hnb_mean_accuracy'] * 100:.2f}% +/- {cv_summary['hnb_std_accuracy'] * 100:.2f}%")
    print(f"NB  Test Accuracy: {nb_metrics['overall_metrics']['accuracy'] * 100:.2f}% | 5-Fold Mean: {cv_summary['nb_mean_accuracy'] * 100:.2f}% +/- {cv_summary['nb_std_accuracy'] * 100:.2f}%")

    # Plot Confusion Matrix
    cm_path = os.path.join(base_dir, "static", "images", "confusion_matrix_fertilizer.png")
    plot_and_save_confusion_matrix(
        cm=np.array(hnb_metrics["confusion_matrix"]),
        class_names=class_names,
        output_path=cm_path,
        title="HNB Fertilizer Recommendation Confusion Matrix (Test Set)"
    )

    # Save artifacts
    saved_dir = os.path.join(base_dir, "model", "saved_models")
    os.makedirs(saved_dir, exist_ok=True)

    hnb_model.save(os.path.join(saved_dir, "fertilizer_hnb_model.joblib"))
    joblib.dump(preprocessor, os.path.join(saved_dir, "fertilizer_preprocessor.joblib"))
    joblib.dump(nb_baseline, os.path.join(saved_dir, "fertilizer_nb_baseline.joblib"))

    return {
        "hnb": hnb_metrics,
        "nb_baseline": nb_metrics,
        "cross_validation": cv_summary
    }


def run_pipeline():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    print(f"Initiating Training Pipeline in base directory: {base_dir}")

    # Ensure output directories exist
    os.makedirs(os.path.join(base_dir, "model", "saved_models"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "static", "images"), exist_ok=True)

    crop_eval = train_and_evaluate_crop_model(base_dir)
    fert_eval = train_and_evaluate_fertilizer_model(base_dir)

    all_metrics = {
        "crop_recommendation": crop_eval,
        "fertilizer_recommendation": fert_eval,
        "metadata": {
            "algorithm": "Hidden Naive Bayes (HNB) based on Jiang et al. (2009)",
            "baseline": "Categorical Naive Bayes (NB)",
            "random_seed": RANDOM_SEED,
            "crop_discretization_bins": 5,
            "fertilizer_discretization_bins": 3,
            "crop_train_split": "80/20 Stratified",
            "fertilizer_train_split": "80/20 Stratified + 5-Fold Stratified CV",
            "smoothing": "Laplace add-1 smoothing"
        }
    }

    metrics_path = os.path.join(base_dir, "model", "saved_models", "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETE. Actual evaluation metrics exported to:")
    print(f"  {metrics_path}")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()
