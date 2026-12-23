"""Evaluation metrics for both tasks and for prediction intervals."""
from __future__ import annotations

import numpy as np

from src.config import CATEGORIES


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    total = float(((actual - actual.mean()) ** 2).sum())
    mse = float((error**2).mean())
    return {
        "mae": float(np.abs(error).mean()),
        "mse": mse,
        "rmse": mse**0.5,
        "r2": 1 - float((error**2).sum()) / total if total > 0 else float("nan"),
        "median_absolute_error": float(np.median(np.abs(error))),
        "direction_accuracy": float(((predicted >= 0) == (actual >= 0)).mean()),
    }


def classification_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Accuracy plus macro and per-class precision, recall and F1."""
    actual, predicted = np.asarray(actual, int), np.asarray(predicted, int)
    n = len(CATEGORIES)
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    hits = np.diag(matrix).astype(float)
    predicted_totals, actual_totals = matrix.sum(axis=0), matrix.sum(axis=1)
    precision = np.divide(hits, predicted_totals, out=np.zeros(n), where=predicted_totals > 0)
    recall = np.divide(hits, actual_totals, out=np.zeros(n), where=actual_totals > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros(n), where=denominator > 0)
    return {
        "accuracy": float(hits.sum() / matrix.sum()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "within_one_category": float((np.abs(actual - predicted) <= 1).mean()),
        "per_class": [
            {"category": CATEGORIES[i], "precision": float(precision[i]),
             "recall": float(recall[i]), "f1": float(f1[i]), "support": int(actual_totals[i])}
            for i in range(n)
        ],
        "confusion_matrix": matrix.tolist(),
        "labels": list(CATEGORIES),
    }


def interval_metrics(actual: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, float)
    inside = (actual >= low) & (actual <= high)
    return {"coverage": float(inside.mean()), "mean_width": float(np.mean(high - low))}
