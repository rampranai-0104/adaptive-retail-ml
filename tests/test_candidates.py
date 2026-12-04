"""Unit tests for candidate pipelines and cutoff-based hyperparameter tuning."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import VotingClassifier

from src.supervised.models import build_pipeline
from src.supervised.tuning import tune_candidate


def _synthetic_frame(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recency_days = rng.uniform(1.0, 60.0, size=n_rows)
    frequency = rng.integers(1, 12, size=n_rows).astype(float)
    monetary = rng.uniform(10.0, 500.0, size=n_rows)
    distinct_products = rng.integers(1, 20, size=n_rows).astype(float)
    return_count = rng.integers(0, 3, size=n_rows).astype(float)
    logit = 0.2 * frequency + 0.002 * monetary - 1.0
    prob = 1.0 / (1.0 + np.exp(-logit))
    label = (rng.uniform(0.0, 1.0, size=n_rows) < prob).astype(int)
    # Guarantee both classes exist on tiny synthetic frames.
    label[0] = 0
    label[1] = 1
    return pd.DataFrame(
        {
            "recency_days": recency_days,
            "frequency": frequency,
            "monetary": monetary,
            "distinct_products": distinct_products,
            "return_count": return_count,
            "label": label,
        }
    )


@pytest.mark.parametrize(
    "model_name",
    ["random_forest", "extra_trees", "xgboost", "adaboost", "soft_voting"],
)
def test_new_candidates_build_and_fit(model_name: str) -> None:
    df = _synthetic_frame(60, seed=7)
    feature_cols = [c for c in df.columns if c != "label"]
    log_cols = ["monetary", "frequency", "distinct_products", "return_count"]

    pipeline = build_pipeline(model_name, feature_cols, log_cols, seed=42)
    pipeline.fit(df[feature_cols], df["label"].to_numpy(dtype=int))
    probs = pipeline.predict_proba(df[feature_cols])[:, 1]
    assert probs.shape == (60,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_unknown_model_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported model_name"):
        build_pipeline(
            "nonexistent_model",
            ["recency_days", "monetary"],
            ["monetary"],
            seed=42,
        )


def test_soft_voting_has_three_estimators() -> None:
    feature_cols = [
        "recency_days",
        "frequency",
        "monetary",
        "distinct_products",
        "return_count",
    ]
    log_cols = ["monetary", "frequency", "distinct_products", "return_count"]
    pipeline = build_pipeline("soft_voting", feature_cols, log_cols, seed=42)

    assert len(pipeline.steps) == 1
    voter = pipeline.steps[-1][1]
    assert isinstance(voter, VotingClassifier)
    assert voter.voting == "soft"
    assert [name for name, _ in voter.estimators] == [
        "logistic_unweighted",
        "random_forest",
        "xgboost",
    ]


def test_tune_candidate_returns_grid_params() -> None:
    train_by_cutoff = {
        "2011-05-09": _synthetic_frame(40, seed=11),
        "2011-06-09": _synthetic_frame(40, seed=12),
        "2011-07-09": _synthetic_frame(40, seed=13),
    }
    feature_cols = [
        "recency_days",
        "frequency",
        "monetary",
        "distinct_products",
        "return_count",
    ]
    log_cols = ["monetary", "frequency", "distinct_products", "return_count"]

    best_params, best_cv_score = tune_candidate(
        model_name="logistic_unweighted",
        train_splits_by_cutoff=train_by_cutoff,
        feature_columns=feature_cols,
        log_columns=log_cols,
        seed=42,
    )
    assert set(best_params.keys()) == {"classifier__C"}
    assert best_params["classifier__C"] in {0.01, 0.1, 1, 10}
    assert 0.0 <= best_cv_score <= 1.0
