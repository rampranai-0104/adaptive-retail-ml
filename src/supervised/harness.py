"""run_experiment: train, evaluate on validation split, and log to MLflow."""

import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from .evaluation import calibration_table, classification_metrics, select_threshold
from .models import build_pipeline

_EXCLUDED_PANEL_COLUMNS = {"CustomerID", "cutoff", "label"}
_DEFAULT_THRESHOLD_GRID = np.round(np.linspace(0.01, 0.99, 99), 4)


def _compute_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    cost_false_negative: float,
    cost_false_positive: float,
) -> float:
    y_pred = y_score >= threshold
    false_negatives = int(np.sum((y_true == 1) & ~y_pred))
    false_positives = int(np.sum((y_true == 0) & y_pred))
    return float(
        cost_false_negative * false_negatives + cost_false_positive * false_positives
    )


def _ensure_tracking_storage(tracking_uri: str) -> None:
    Path("mlruns").mkdir(parents=True, exist_ok=True)
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)


def run_experiment(
    model_name: str,
    splits: dict[str, pd.DataFrame],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train on train split, evaluate on validation split, and log to MLflow."""
    sup_cfg = config.get("supervised", config)

    cost_fn = float(sup_cfg["cost_false_negative"])
    cost_fp = float(sup_cfg["cost_false_positive"])
    seed = int(sup_cfg["random_seed"])
    tracking_uri = str(sup_cfg["mlflow_tracking_uri"])
    experiment_name = str(sup_cfg["mlflow_experiment"])
    log_columns = list(sup_cfg["log_transform_columns"])
    sensitivity_ratios = [float(r) for r in sup_cfg["sensitivity_cost_ratios"]]

    train_df = splits["train"]
    validation_df = splits["validation"]

    feature_columns = [
        col for col in train_df.columns if col not in _EXCLUDED_PANEL_COLUMNS
    ]
    X_train = train_df[feature_columns]
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = validation_df[feature_columns]
    y_val = validation_df["label"].to_numpy(dtype=int)

    pipeline = build_pipeline(
        model_name=model_name,
        feature_columns=feature_columns,
        log_columns=log_columns,
        seed=seed,
    )
    pipeline.fit(X_train, y_train)

    y_val_score = pipeline.predict_proba(X_val)[:, 1]
    degenerate = bool(np.ptp(y_val_score) == 0.0)

    chosen_threshold = select_threshold(
        y_true=y_val,
        y_score=y_val_score,
        cost_false_negative=cost_fn,
        cost_false_positive=cost_fp,
        grid=_DEFAULT_THRESHOLD_GRID,
    )
    analytic_threshold = float(cost_fp / (cost_fp + cost_fn))

    metrics = classification_metrics(
        y_true=y_val,
        y_score=y_val_score,
        threshold=chosen_threshold,
    )
    validation_cost = _compute_cost(
        y_true=y_val,
        y_score=y_val_score,
        threshold=chosen_threshold,
        cost_false_negative=cost_fn,
        cost_false_positive=cost_fp,
    )

    sensitivity_rows = []
    for ratio in sensitivity_ratios:
        ratio_c_fn = ratio * cost_fp
        ratio_threshold = select_threshold(
            y_true=y_val,
            y_score=y_val_score,
            cost_false_negative=ratio_c_fn,
            cost_false_positive=cost_fp,
            grid=_DEFAULT_THRESHOLD_GRID,
        )
        ratio_cost = _compute_cost(
            y_true=y_val,
            y_score=y_val_score,
            threshold=ratio_threshold,
            cost_false_negative=ratio_c_fn,
            cost_false_positive=cost_fp,
        )
        sensitivity_rows.append(
            {
                "cost_ratio": ratio,
                "chosen_threshold": float(ratio_threshold),
                "validation_cost": float(ratio_cost),
            }
        )

    calibration_df = calibration_table(y_true=y_val, y_score=y_val_score, n_bins=10)

    _ensure_tracking_storage(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(
            {
                "model_name": model_name,
                "cost_ratio": float(cost_fn / cost_fp),
                "threshold": float(chosen_threshold),
                "analytic_threshold": float(analytic_threshold),
                "random_seed": seed,
                "n_features": len(feature_columns),
                "n_train_rows": len(train_df),
                "degenerate": degenerate,
            }
        )
        mlflow.log_metrics({**metrics, "validation_cost": validation_cost})
        mlflow.log_dict({"sensitivity": sensitivity_rows}, "sensitivity.json")

        with tempfile.TemporaryDirectory() as tmp_dir:
            cal_path = Path(tmp_dir) / "calibration_table.csv"
            calibration_df.to_csv(cal_path, index=False)
            mlflow.log_artifact(str(cal_path))

        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            skops_trusted_types=["numpy.dtype"],
        )
        run_id = run.info.run_id

    return {
        **metrics,
        "analytic_threshold": analytic_threshold,
        "validation_cost": validation_cost,
        "degenerate": degenerate,
        "sensitivity": sensitivity_rows,
        "run_id": run_id,
    }
