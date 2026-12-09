"""Evaluation metrics calculation and reporting module.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Author / Role: Senior ML Engineer & Academic Mentor

NON-NEGOTIABLE RULE:
All metrics computed here are calculated directly on actual ground truth and
model predictions. Never hardcode or invent any results.
"""

from typing import Any, Dict, List, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    class_names: List[str],
    dataset_name: str,
    model_name: str,
    train_count: int,
    test_count: int
) -> Dict[str, Any]:
    """Computes comprehensive multiclass classification metrics with explicit averaging methods.
    
    Args:
        y_true: Ground truth target labels (integer or string).
        y_pred: Predicted target labels (integer or string).
        class_names: Ordered list of class label names.
        dataset_name: 'Crop Recommendation' or 'Fertilizer Recommendation'.
        model_name: 'Hidden Naive Bayes (HNB)' or baseline name.
        train_count: Number of training samples.
        test_count: Number of testing samples.
        
    Returns:
        Structured metrics dictionary.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Per-class detailed dictionary
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "dataset_name": dataset_name,
        "model_name": model_name,
        "sample_counts": {
            "train_samples": int(train_count),
            "test_samples": int(test_count),
            "total_samples": int(train_count + test_count)
        },
        "num_classes": len(class_names),
        "class_names": class_names,
        "overall_metrics": {
            "accuracy": round(acc, 4),
            "macro_precision": round(prec_macro, 4),
            "weighted_precision": round(prec_weighted, 4),
            "macro_recall": round(rec_macro, 4),
            "weighted_recall": round(rec_weighted, 4),
            "macro_f1": round(f1_macro, 4),
            "weighted_f1": round(f1_weighted, 4),
            "averaging_notes": "Macro averages give equal weight to each class; Weighted averages weight each class by its support."
        },
        "per_class_report": {
            cls_name: {
                "precision": round(float(metrics.get("precision", 0.0)), 4),
                "recall": round(float(metrics.get("recall", 0.0)), 4),
                "f1_score": round(float(metrics.get("f1-score", 0.0)), 4),
                "support": int(metrics.get("support", 0))
            }
            for cls_name, metrics in report_dict.items()
            if cls_name in class_names
        },
        "confusion_matrix": cm
    }
