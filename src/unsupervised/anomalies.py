"""Isolation Forest and LOF anomaly scoring."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from src.supervised.models import build_pipeline


def prepare_anomaly_matrix(
    customer_features: pd.DataFrame,
    feature_columns: Sequence[str],
    log_columns: Sequence[str],
) -> np.ndarray:
    """Apply the Phase 4 log1p, median imputation, and scaling steps without labels."""
    feature_list = list(feature_columns)
    preprocessor_pipeline = build_pipeline(
        model_name="logistic_unweighted",
        feature_columns=feature_list,
        log_columns=log_columns,
        seed=0,
    )[:-1]
    return preprocessor_pipeline.fit_transform(customer_features[feature_list])


def fit_isolation_forest(
    X: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, IsolationForest]:
    """Fit Isolation Forest and return unusual-behavior scores (higher = more unusual)."""
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
    )
    model.fit(X)
    scores = -model.score_samples(X)
    return scores.astype(float), model


def fit_lof(
    X: np.ndarray,
    n_neighbors: int = 20,
) -> tuple[np.ndarray, LocalOutlierFactor]:
    """Fit Local Outlier Factor and return unusual-behavior scores (higher = more unusual)."""
    model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=False)
    model.fit_predict(X)
    scores = -model.negative_outlier_factor_
    return scores.astype(float), model


def top_k_overlap(
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    k: int,
) -> dict[str, Any]:
    """Compute top-k indices for each scorer and their intersection count and share."""
    if k <= 0:
        raise ValueError("k must be positive.")
    arr_a = np.asarray(scores_a, dtype=float)
    arr_b = np.asarray(scores_b, dtype=float)
    effective_k = min(int(k), len(arr_a), len(arr_b))
    top_a = np.argsort(-arr_a, kind="mergesort")[:effective_k]
    top_b = np.argsort(-arr_b, kind="mergesort")[:effective_k]
    overlap_indices = sorted(set(top_a.tolist()) & set(top_b.tolist()))
    overlap_count = len(overlap_indices)
    return {
        "top_a": top_a,
        "top_b": top_b,
        "overlap_indices": overlap_indices,
        "overlap_count": overlap_count,
        "overlap_share": float(overlap_count / float(effective_k)),
    }
