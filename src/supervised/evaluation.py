"""Classification metrics, cost-aware threshold selection, and calibration."""

from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: ArrayLike,
    y_score: ArrayLike,
    threshold: float,
) -> dict[str, float | int]:
    """Compute threshold-free and thresholded binary classification metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    y_pred = (y_score_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_score_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_score_arr)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "threshold": float(threshold),
        "positive_rate": float(np.mean(y_true_arr)),
    }


def select_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    cost_false_negative: float,
    cost_false_positive: float,
    grid: Iterable[float],
) -> float:
    """Return the threshold in grid that minimizes total misclassification cost.

    Ties are broken deterministically in favor of the lowest threshold.
    """
    sorted_grid = sorted(float(threshold) for threshold in grid)
    if not sorted_grid:
        raise ValueError("Threshold grid must not be empty.")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    is_positive = y_true_arr == 1
    is_negative = ~is_positive

    best_threshold = sorted_grid[0]
    best_cost = float("inf")

    for threshold in sorted_grid:
        predicted_positive = y_score_arr >= threshold
        false_negatives = int(np.sum(is_positive & ~predicted_positive))
        false_positives = int(np.sum(is_negative & predicted_positive))
        cost = (
            float(cost_false_negative) * false_negatives
            + float(cost_false_positive) * false_positives
        )
        # Strict inequality keeps the lowest threshold on ties.
        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    return float(best_threshold)


def calibration_table(
    y_true: ArrayLike,
    y_score: ArrayLike,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute mean predicted probability, observed positive rate, and count per bin."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive.")

    y_true_arr = np.asarray(y_true, dtype=float)
    y_score_arr = np.asarray(y_score, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == 0:
            in_bin = (y_score_arr >= low) & (y_score_arr <= high)
        else:
            in_bin = (y_score_arr > low) & (y_score_arr <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            mean_pred = float(np.mean(y_score_arr[in_bin]))
            obs_rate = float(np.mean(y_true_arr[in_bin]))
        else:
            mean_pred = float("nan")
            obs_rate = float("nan")

        rows.append(
            {
                "bin_lower": low,
                "bin_upper": high,
                "mean_predicted_probability": mean_pred,
                "observed_positive_rate": obs_rate,
                "count": count,
            }
        )

    return pd.DataFrame(rows)


def calibration_table_for_saved_model(
    model_path: str | Path,
    panel_df: pd.DataFrame,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Score a saved pipeline on panel_df without retraining and return calibration_table."""
    model = joblib.load(model_path)
    excluded = {"CustomerID", "cutoff", "label"}
    feature_columns = [col for col in panel_df.columns if col not in excluded]
    y_score = model.predict_proba(panel_df[feature_columns])[:, 1]
    y_true = panel_df["label"].to_numpy(dtype=int)
    return calibration_table(y_true=y_true, y_score=y_score, n_bins=n_bins)
