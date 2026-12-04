"""Unit and smoke tests for Phase 4 supervised pipeline."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score

from src.data.loading import clean, load_raw
from src.features.splits import build_panel, split_panel
from src.supervised.evaluation import classification_metrics, select_threshold
from src.supervised.harness import run_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
RAW_PATH = REPO_ROOT / "data" / "raw" / "Online Retail.xlsx"
TEST_EXPERIMENT_NAME = "test_phase4_supervised"


def _load_test_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = copy.deepcopy(yaml.safe_load(config_file))
    config["supervised"]["mlflow_experiment"] = TEST_EXPERIMENT_NAME
    return config


def _synthetic_panel_split(
    n_rows: int,
    seed: int,
    cutoff: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recency_days = rng.uniform(1.0, 90.0, size=n_rows)
    frequency = rng.integers(1, 15, size=n_rows)
    monetary = rng.uniform(10.0, 1000.0, size=n_rows)
    avg_order_value = monetary / frequency
    avg_items_per_order = rng.uniform(1.0, 10.0, size=n_rows)
    distinct_products = rng.integers(1, 30, size=n_rows)
    tenure_days = recency_days + rng.uniform(0.0, 180.0, size=n_rows)
    avg_days_between_purchases = np.where(
        frequency > 1,
        rng.uniform(1.0, 40.0, size=n_rows),
        np.nan,
    )
    return_count = rng.integers(0, 3, size=n_rows)
    return_share = return_count / (frequency + return_count)

    logit = -0.04 * recency_days + 0.25 * frequency + 0.002 * monetary - 0.5
    prob = 1.0 / (1.0 + np.exp(-logit))
    label = (rng.uniform(0.0, 1.0, size=n_rows) < prob).astype(int)

    return pd.DataFrame(
        {
            "CustomerID": np.arange(1, n_rows + 1, dtype=float),
            "cutoff": pd.Timestamp(cutoff),
            "recency_days": recency_days,
            "frequency": frequency.astype(float),
            "monetary": monetary,
            "avg_order_value": avg_order_value,
            "avg_items_per_order": avg_items_per_order,
            "distinct_products": distinct_products.astype(float),
            "tenure_days": tenure_days,
            "avg_days_between_purchases": avg_days_between_purchases,
            "return_count": return_count.astype(float),
            "return_share": return_share,
            "label": label,
        }
    )


def test_select_threshold_minimises_cost() -> None:
    y_true = [1, 1, 0, 0]
    y_score = [0.9, 0.4, 0.3, 0.1]
    # t=0.2 -> 0 FN, 1 FP (cost 1); t=0.35 -> 0 FN, 0 FP (cost 0); t=0.5 -> 1 FN, 0 FP (cost 5)
    chosen = select_threshold(
        y_true=y_true,
        y_score=y_score,
        cost_false_negative=5,
        cost_false_positive=1,
        grid=[0.2, 0.35, 0.5],
    )
    assert chosen == 0.35


def test_select_threshold_tie_breaks_low() -> None:
    y_true = [1, 0]
    y_score = [0.8, 0.2]
    # Both 0.4 and 0.6 give 0 FN and 0 FP (cost 0); tie breaks to lowest threshold 0.4.
    chosen = select_threshold(
        y_true=y_true,
        y_score=y_score,
        cost_false_negative=5,
        cost_false_positive=1,
        grid=[0.6, 0.4],
    )
    assert chosen == 0.4


def test_pr_auc_matches_sklearn() -> None:
    y_true = [1, 0, 1, 0, 1, 0]
    y_score = [0.9, 0.7, 0.6, 0.4, 0.2, 0.1]
    metrics = classification_metrics(y_true, y_score, threshold=0.5)
    expected_pr_auc = average_precision_score(y_true, y_score)
    assert metrics["pr_auc"] == pytest.approx(expected_pr_auc)


def test_dummy_pr_auc_near_prior() -> None:
    config = _load_test_config()
    splits = {
        "train": _synthetic_panel_split(400, seed=10, cutoff="2011-05-09"),
        "validation": _synthetic_panel_split(400, seed=11, cutoff="2011-08-09"),
    }
    result = run_experiment("dummy", splits, config)
    assert result["degenerate"] is True
    assert abs(result["pr_auc"] - result["positive_rate"]) <= 0.01


def test_harness_ignores_test_split() -> None:
    config = _load_test_config()
    train_df = _synthetic_panel_split(200, seed=20, cutoff="2011-05-09")
    val_df = _synthetic_panel_split(150, seed=21, cutoff="2011-08-09")
    real_test_df = _synthetic_panel_split(120, seed=22, cutoff="2011-10-09")

    corrupted_test_df = real_test_df.copy()
    corrupted_test_df["label"] = 1
    corrupted_test_df["monetary"] = np.nan

    res_real = run_experiment(
        "logistic",
        {"train": train_df, "validation": val_df, "test": real_test_df},
        config,
    )
    res_corrupted = run_experiment(
        "logistic",
        {"train": train_df, "validation": val_df, "test": corrupted_test_df},
        config,
    )

    metric_keys = [k for k in res_real if k != "run_id"]
    for key in metric_keys:
        assert res_real[key] == res_corrupted[key]


def test_real_data_smoke() -> None:
    if not RAW_PATH.exists():
        pytest.skip(f"Missing real dataset at {RAW_PATH}")

    config = _load_test_config()
    raw = load_raw(RAW_PATH)
    transactions, _ = clean(raw)
    all_cutoffs = [
        cutoff
        for values in config["cutoffs"].values()
        for cutoff in values
    ]
    panel = build_panel(transactions, all_cutoffs)
    splits = split_panel(panel)

    bounded_keys = (
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "positive_rate",
    )
    for model_name in ("dummy", "logistic"):
        res = run_experiment(model_name, splits, config)
        for key in bounded_keys:
            assert 0.0 <= res[key] <= 1.0, f"{model_name} {key}={res[key]} out of [0, 1]"
        if model_name == "logistic":
            assert res["pr_auc"] > res["positive_rate"]
