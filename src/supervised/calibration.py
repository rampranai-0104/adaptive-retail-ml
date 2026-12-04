"""Calibration metrics, out-of-fold scoring, and isotonic probability mapping."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.isotonic import IsotonicRegression

from .evaluation import calibration_table
from .models import build_pipeline


def expected_calibration_error(
    y_true: ArrayLike,
    y_score: ArrayLike,
    n_bins: int = 10,
) -> float:
    """Compute weighted Expected Calibration Error across equal-width probability bins."""
    y_true_arr = np.asarray(y_true, dtype=float)
    total_count = len(y_true_arr)
    if total_count == 0:
        raise ValueError("y_true must not be empty.")

    cal_df = calibration_table(y_true_arr, y_score, n_bins=n_bins)
    non_empty = cal_df.loc[cal_df["count"] > 0]
    gaps = (
        non_empty["mean_predicted_probability"] - non_empty["observed_positive_rate"]
    ).abs()
    ece = ((non_empty["count"] / float(total_count)) * gaps).sum()
    return float(ece)


def out_of_fold_scores(
    model_name: str,
    train_splits_by_cutoff: Mapping[str, pd.DataFrame],
    feature_columns: Sequence[str],
    log_columns: Sequence[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leave-one-cutoff-out predicted probabilities on the train split."""
    cutoffs = sorted(train_splits_by_cutoff.keys())
    if len(cutoffs) < 2:
        raise ValueError(
            "At least two train cutoffs are required for leave-one-cutoff-out scoring."
        )

    feature_list = list(feature_columns)
    oof_scores_list: list[np.ndarray] = []
    oof_labels_list: list[np.ndarray] = []

    for held_out in cutoffs:
        fit_frames = [
            train_splits_by_cutoff[cutoff]
            for cutoff in cutoffs
            if cutoff != held_out
        ]
        fit_df = pd.concat(fit_frames, ignore_index=True)
        held_out_df = train_splits_by_cutoff[held_out]

        pipeline = build_pipeline(
            model_name=model_name,
            feature_columns=feature_list,
            log_columns=log_columns,
            seed=seed,
        )
        pipeline.fit(fit_df[feature_list], fit_df["label"].to_numpy(dtype=int))

        fold_scores = pipeline.predict_proba(held_out_df[feature_list])[:, 1]
        fold_labels = held_out_df["label"].to_numpy(dtype=int)

        oof_scores_list.append(fold_scores)
        oof_labels_list.append(fold_labels)

    return np.concatenate(oof_scores_list), np.concatenate(oof_labels_list)


def fit_isotonic(
    oof_scores: ArrayLike,
    oof_labels: ArrayLike,
) -> IsotonicRegression:
    """Fit an isotonic calibration map with out-of-bounds clipping."""
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(np.asarray(oof_scores, dtype=float), np.asarray(oof_labels, dtype=int))
    return iso
