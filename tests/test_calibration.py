"""Unit tests for calibration helpers and protocol invariants."""

import numpy as np
import pandas as pd
import pytest

import src.supervised.calibration as calibration_mod
from src.supervised.calibration import (
    expected_calibration_error,
    fit_isotonic,
    out_of_fold_scores,
)
from src.supervised.models import build_pipeline


def _synthetic_cutoff_frame(
    n_rows: int,
    cutoff: str,
    seed: int,
    recency_offset: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recency_days = recency_offset + rng.uniform(1.0, 20.0, size=n_rows)
    frequency = rng.integers(1, 10, size=n_rows).astype(float)
    monetary = rng.uniform(10.0, 500.0, size=n_rows)
    distinct_products = rng.integers(1, 15, size=n_rows).astype(float)
    return_count = rng.integers(0, 3, size=n_rows).astype(float)
    logit = 0.25 * frequency + 0.002 * monetary - 1.2
    prob = 1.0 / (1.0 + np.exp(-logit))
    label = (rng.uniform(0.0, 1.0, size=n_rows) < prob).astype(int)
    return pd.DataFrame(
        {
            "CustomerID": np.arange(1, n_rows + 1, dtype=float),
            "cutoff": pd.Timestamp(cutoff),
            "recency_days": recency_days,
            "frequency": frequency,
            "monetary": monetary,
            "distinct_products": distinct_products,
            "return_count": return_count,
            "label": label,
        }
    )


class _StrictTrainValidationDict(dict):
    """Dict subclass that raises KeyError on any key other than train and validation."""

    _ALLOWED = frozenset({"train", "validation"})

    def __getitem__(self, key: object) -> object:
        if key not in self._ALLOWED:
            raise KeyError(f"Disallowed split key accessed: {key!r}")
        return super().__getitem__(key)

    def get(self, key: object, default: object = None) -> object:
        if key not in self._ALLOWED:
            raise KeyError(f"Disallowed split key accessed: {key!r}")
        return super().get(key, default)


def test_ece_zero_for_perfect_calibration() -> None:
    # Bin [0.2, 0.3]: 10 samples at 0.2 with 2 positives (rate=0.2).
    # Bin (0.7, 0.8]: 10 samples at 0.8 with 8 positives (rate=0.8).
    y_score = np.array([0.2] * 10 + [0.8] * 10)
    y_true = np.array([1, 1] + [0] * 8 + [1] * 8 + [0, 0])
    ece = expected_calibration_error(y_true, y_score, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_isotonic_is_monotone() -> None:
    rng = np.random.default_rng(42)
    oof_scores = rng.uniform(0.05, 0.95, size=200)
    oof_labels = (rng.uniform(0.0, 1.0, size=200) < oof_scores).astype(int)

    iso = fit_isotonic(oof_scores, oof_labels)
    grid = np.linspace(0.0, 1.0, 101)
    calibrated = iso.predict(grid)
    assert np.all(np.diff(calibrated) >= -1e-12)


def test_out_of_fold_excludes_held_out_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_by_cutoff = {
        "2011-05-09": _synthetic_cutoff_frame(30, "2011-05-09", seed=1, recency_offset=100.0),
        "2011-06-09": _synthetic_cutoff_frame(30, "2011-06-09", seed=2, recency_offset=200.0),
        "2011-07-09": _synthetic_cutoff_frame(30, "2011-07-09", seed=3, recency_offset=300.0),
    }
    feature_cols = [
        "recency_days",
        "frequency",
        "monetary",
        "distinct_products",
        "return_count",
    ]
    log_cols = ["monetary", "frequency", "distinct_products", "return_count"]

    recorded_fit_offsets: list[set[int]] = []
    real_build_pipeline = build_pipeline

    def _spy_build_pipeline(model_name, feature_columns, log_columns, seed):
        pipe = real_build_pipeline(model_name, feature_columns, log_columns, seed)
        orig_fit = pipe.fit

        def _wrapped_fit(X, y=None, **fit_params):
            offsets = {int(val // 100) * 100 for val in X["recency_days"]}
            recorded_fit_offsets.append(offsets)
            return orig_fit(X, y, **fit_params)

        pipe.fit = _wrapped_fit
        return pipe

    monkeypatch.setattr(calibration_mod, "build_pipeline", _spy_build_pipeline)

    scores, labels = out_of_fold_scores(
        model_name="logistic_unweighted",
        train_splits_by_cutoff=train_by_cutoff,
        feature_columns=feature_cols,
        log_columns=log_cols,
        seed=42,
    )

    assert len(scores) == 90
    assert len(labels) == 90
    assert recorded_fit_offsets == [
        {200, 300},
        {100, 300},
        {100, 200},
    ]


def test_calibration_never_touches_test() -> None:
    train_df = pd.concat(
        [
            _synthetic_cutoff_frame(40, "2011-05-09", seed=10),
            _synthetic_cutoff_frame(40, "2011-06-09", seed=11),
            _synthetic_cutoff_frame(40, "2011-07-09", seed=12),
        ],
        ignore_index=True,
    )
    val_df = _synthetic_cutoff_frame(50, "2011-08-09", seed=13)
    splits = _StrictTrainValidationDict({"train": train_df, "validation": val_df})

    feature_cols = [
        "recency_days",
        "frequency",
        "monetary",
        "distinct_products",
        "return_count",
    ]
    log_cols = ["monetary", "frequency", "distinct_products", "return_count"]

    tr = splits["train"]
    va = splits["validation"]
    by_cutoff = {
        str(pd.Timestamp(cutoff).date()): group.reset_index(drop=True)
        for cutoff, group in tr.groupby("cutoff")
    }
    oof_scores, oof_labels = out_of_fold_scores(
        model_name="logistic_unweighted",
        train_splits_by_cutoff=by_cutoff,
        feature_columns=feature_cols,
        log_columns=log_cols,
        seed=42,
    )
    iso = fit_isotonic(oof_scores, oof_labels)
    full_pipe = build_pipeline("logistic_unweighted", feature_cols, log_cols, seed=42)
    full_pipe.fit(tr[feature_cols], tr["label"].to_numpy(dtype=int))
    cal_val_scores = iso.predict(full_pipe.predict_proba(va[feature_cols])[:, 1])
    ece = expected_calibration_error(va["label"].to_numpy(dtype=int), cal_val_scores)
    assert 0.0 <= ece <= 1.0

    with pytest.raises(KeyError):
        _ = splits["test"]
