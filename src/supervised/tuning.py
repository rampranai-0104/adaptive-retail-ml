"""Hyperparameter tuning with leave-one-cutoff-out cross-validation."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from .models import build_pipeline


def _param_grid(model_name: str, step_name: str) -> dict[str, list[Any]]:
    if model_name in ("random_forest", "extra_trees"):
        return {
            f"{step_name}__n_estimators": [200, 400],
            f"{step_name}__min_samples_leaf": [10, 20, 50],
            f"{step_name}__max_features": ["sqrt", 0.5],
        }
    if model_name == "xgboost":
        return {
            f"{step_name}__max_depth": [3, 4, 6],
            f"{step_name}__learning_rate": [0.02, 0.05, 0.1],
            f"{step_name}__subsample": [0.7, 0.9],
            f"{step_name}__min_child_weight": [1, 5, 20],
        }
    if model_name == "adaboost":
        return {
            f"{step_name}__learning_rate": [0.1, 0.5, 1.0],
            f"{step_name}__estimator__max_depth": [1, 2, 3],
        }
    if model_name == "logistic_unweighted":
        return {
            f"{step_name}__C": [0.01, 0.1, 1, 10],
        }
    raise ValueError(f"Tuning grid not defined for model_name: {model_name!r}")


def tune_candidate(
    model_name: str,
    train_splits_by_cutoff: Mapping[str, pd.DataFrame],
    feature_columns: Sequence[str],
    log_columns: Sequence[str],
    seed: int,
) -> tuple[dict[str, Any], float]:
    """Tune a candidate pipeline with leave-one-cutoff-out RandomizedSearchCV."""
    cutoffs = sorted(train_splits_by_cutoff.keys())
    if len(cutoffs) < 2:
        raise ValueError(
            "At least two train cutoffs are required for leave-one-cutoff-out tuning."
        )

    frames = []
    cutoff_ranges: list[tuple[str, int, int]] = []
    offset = 0
    for cutoff in cutoffs:
        df = train_splits_by_cutoff[cutoff]
        frames.append(df)
        next_offset = offset + len(df)
        cutoff_ranges.append((cutoff, offset, next_offset))
        offset = next_offset

    full_df = pd.concat(frames, ignore_index=True)
    cv_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for held_out, start, end in cutoff_ranges:
        eval_indices = np.arange(start, end)
        fit_indices = np.concatenate(
            [np.arange(s, e) for c, s, e in cutoff_ranges if c != held_out]
        )
        cv_splits.append((fit_indices, eval_indices))

    pipeline = build_pipeline(
        model_name=model_name,
        feature_columns=feature_columns,
        log_columns=log_columns,
        seed=seed,
    )
    final_step_name = pipeline.steps[-1][0]
    param_distributions = _param_grid(model_name, final_step_name)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="average_precision",
        cv=cv_splits,
        random_state=seed,
        n_jobs=1,
    )
    X_train = full_df[list(feature_columns)]
    y_train = full_df["label"].to_numpy(dtype=int)
    search.fit(X_train, y_train)

    return dict(search.best_params_), float(search.best_score_)
