"""Data-drift checks using SciPy KS tests and Population Stability Index (PSI)."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy import stats

from src.features.rfm import FEATURE_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURES: list[str] = list(FEATURE_COLUMNS)
TIME_INDICATOR_FEATURES: list[str] = ["tenure_days"]
DUPLICATE_GROUPS: list[list[str]] = [["return_count", "return_share"]]
DISCLAIMER_TEXT = (
    "This compares two training-period snapshots of the panel. "
    "No production traffic has been monitored."
)
TRIGGER_NOTE_TEXT = (
    "Tenure is a time indicator and is excluded from the trigger count. "
    "return_count and return_share are counted once."
)
_EPSILON = 1e-6


def _load_config(config: Mapping[str, Any] | str | Path | None) -> Mapping[str, Any]:
    if config is None:
        config_path = REPO_ROOT / "config.yaml"
        with config_path.open(encoding="utf-8") as f:
            return yaml.safe_load(f)
    if isinstance(config, (str, Path)):
        with Path(config).open(encoding="utf-8") as f:
            return yaml.safe_load(f)
    return config


def _allowed_cutoffs(cfg: Mapping[str, Any]) -> set[pd.Timestamp]:
    cutoffs = cfg.get("cutoffs", {})
    allowed: set[pd.Timestamp] = set()
    for split_name in ("train", "validation"):
        for value in cutoffs.get(split_name, []):
            allowed.add(pd.Timestamp(value))
    return allowed


def _read_cutoff_frame(panel_path: Path, cutoff: pd.Timestamp) -> pd.DataFrame:
    table = pq.read_table(
        panel_path,
        columns=FEATURES,
        filters=[("cutoff", "==", cutoff.to_pydatetime())],
    )
    return table.to_pandas().loc[:, FEATURES].reset_index(drop=True)


def load_drift_inputs(
    panel_path: str | Path,
    reference_cutoff: str | datetime | pd.Timestamp,
    current_cutoff: str | datetime | pd.Timestamp,
    config: Mapping[str, Any] | str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load filtered model features for allowed train/validation cutoffs only."""
    cfg = _load_config(config)
    allowed = _allowed_cutoffs(cfg)

    ref_ts = pd.Timestamp(reference_cutoff)
    cur_ts = pd.Timestamp(current_cutoff)
    if pd.isna(ref_ts) or ref_ts not in allowed:
        raise ValueError(
            f"Disallowed reference_cutoff {reference_cutoff!r}; "
            f"allowed train/validation cutoffs: {sorted(str(c.date()) for c in allowed)}"
        )
    if pd.isna(cur_ts) or cur_ts not in allowed:
        raise ValueError(
            f"Disallowed current_cutoff {current_cutoff!r}; "
            f"allowed train/validation cutoffs: {sorted(str(c.date()) for c in allowed)}"
        )

    path = Path(panel_path)
    return _read_cutoff_frame(path, ref_ts), _read_cutoff_frame(path, cur_ts)


def ks_test_per_feature(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> pd.DataFrame:
    """Run two-sample KS test on non-null values and compute NaN shares per feature."""
    rows: list[dict[str, Any]] = []
    for feature in reference.columns:
        if feature not in current.columns:
            raise ValueError(f"Feature {feature!r} missing from current DataFrame")

        ref_series = pd.to_numeric(reference[feature], errors="coerce")
        cur_series = pd.to_numeric(current[feature], errors="coerce")

        nan_share_ref = float(ref_series.isna().mean()) if len(ref_series) else 0.0
        nan_share_cur = float(cur_series.isna().mean()) if len(cur_series) else 0.0

        ref_valid = ref_series.dropna().to_numpy(dtype=float)
        cur_valid = cur_series.dropna().to_numpy(dtype=float)

        if len(ref_valid) == 0 or len(cur_valid) == 0:
            ks_stat = float("nan")
            ks_pval = 1.0
        else:
            res = stats.ks_2samp(ref_valid, cur_valid)
            ks_stat = float(res.statistic)
            ks_pval = float(res.pvalue)

        rows.append(
            {
                "feature": str(feature),
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_pval,
                "nan_share_reference": nan_share_ref,
                "nan_share_current": nan_share_cur,
            }
        )

    return pd.DataFrame(rows)


def psi(
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    bins: int = 10,
) -> tuple[float, bool]:
    """Compute Population Stability Index using reference quantile bins.

    Returns (psi_value, is_constant). Constant reference features return (0.0, True).
    """
    ref_arr = np.asarray(reference, dtype=float)
    cur_arr = np.asarray(current, dtype=float)
    ref_valid = ref_arr[~np.isnan(ref_arr)]
    cur_valid = cur_arr[~np.isnan(cur_arr)]

    if len(ref_valid) == 0 or len(cur_valid) == 0:
        return 0.0, True

    if np.min(ref_valid) == np.max(ref_valid):
        return 0.0, True

    edges = np.unique(np.quantile(ref_valid, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) <= 2:
        edges = np.unique(
            np.linspace(float(np.min(ref_valid)), float(np.max(ref_valid)), bins + 1)
        )
    if len(edges) <= 1:
        return 0.0, True

    interior_edges = edges[1:-1]
    n_bins = len(interior_edges) + 1
    ref_counts = np.bincount(
        np.searchsorted(interior_edges, ref_valid, side="right"),
        minlength=n_bins,
    )
    cur_counts = np.bincount(
        np.searchsorted(interior_edges, cur_valid, side="right"),
        minlength=n_bins,
    )

    ref_pct = np.clip(ref_counts / len(ref_valid), _EPSILON, None)
    cur_pct = np.clip(cur_counts / len(cur_valid), _EPSILON, None)
    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi_val, False


def _counts_toward_trigger(feature: str) -> bool:
    if feature in TIME_INDICATOR_FEATURES:
        return False
    for group in DUPLICATE_GROUPS:
        if feature in group[1:]:
            return False
    return True


def summarise_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    alpha: float = 0.01,
    psi_threshold: float = 0.2,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Summarise KS test, PSI, NaN shares, drift flags, and trigger counts."""
    ks_df = ks_test_per_feature(reference, current)
    psi_values: list[float] = []
    constant_flags: list[bool] = []
    drifted_flags: list[bool] = []
    trigger_flags: list[bool] = []

    for row in ks_df.itertuples(index=False):
        psi_val, is_const = psi(reference[row.feature], current[row.feature])
        is_drifted = bool((row.ks_pvalue < alpha) or (psi_val > psi_threshold))
        psi_values.append(psi_val)
        constant_flags.append(is_const)
        drifted_flags.append(is_drifted)
        trigger_flags.append(_counts_toward_trigger(str(row.feature)))

    summary = ks_df.copy()
    summary.insert(3, "psi", psi_values)
    summary.insert(4, "is_constant", constant_flags)
    summary["drifted"] = drifted_flags
    summary["counts_toward_trigger"] = trigger_flags
    cols = [
        "feature",
        "ks_statistic",
        "ks_pvalue",
        "psi",
        "is_constant",
        "nan_share_reference",
        "nan_share_current",
        "drifted",
        "counts_toward_trigger",
    ]
    summary = summary.loc[:, cols]

    trigger_total = int(summary["counts_toward_trigger"].sum())
    trigger_drifted = int(
        (summary["drifted"] & summary["counts_toward_trigger"]).sum()
    )
    return summary, {
        "trigger_features_drifted": trigger_drifted,
        "trigger_features_total": trigger_total,
    }


def predicted_probability_drift(
    reference_probs: pd.Series | np.ndarray | list[float],
    current_probs: pd.Series | np.ndarray | list[float],
) -> dict[str, float]:
    """Compare predicted probability distributions with SciPy ks_2samp."""
    ref_arr = np.asarray(reference_probs, dtype=float)
    cur_arr = np.asarray(current_probs, dtype=float)
    ref_valid = ref_arr[~np.isnan(ref_arr)]
    cur_valid = cur_arr[~np.isnan(cur_arr)]
    if len(ref_valid) == 0 or len(cur_valid) == 0:
        raise ValueError("reference_probs and current_probs must contain non-null values")

    res = stats.ks_2samp(ref_valid, cur_valid)
    return {
        "ks_statistic": float(res.statistic),
        "ks_pvalue": float(res.pvalue),
        "mean_difference": float(np.mean(cur_valid) - np.mean(ref_valid)),
    }


def positive_rate_drift(
    reference_rate: float,
    current_rate: float,
    n_reference: int,
    n_current: int,
) -> dict[str, float]:
    """Compute rate difference and two-proportion z statistic from summary inputs."""
    if n_reference <= 0 or n_current <= 0:
        raise ValueError("n_reference and n_current must be positive")
    if not (0.0 <= reference_rate <= 1.0) or not (0.0 <= current_rate <= 1.0):
        raise ValueError("Rates must lie in [0.0, 1.0]")

    diff = float(reference_rate - current_rate)
    pooled = (reference_rate * n_reference + current_rate * n_current) / (
        n_reference + n_current
    )
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_reference + 1.0 / n_current))
    z_stat = 0.0 if se == 0.0 else float(diff / se)
    return {
        "rate_difference": diff,
        "z_statistic": z_stat,
    }


def write_drift_report(
    summary: pd.DataFrame,
    reference_meta: Mapping[str, Any],
    current_meta: Mapping[str, Any],
    output_path: str | Path,
    alpha: float = 0.01,
    psi_threshold: float = 0.2,
) -> Path:
    """Write a self-contained HTML data-drift report to output_path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    has_trigger_col = "counts_toward_trigger" in summary.columns
    if summary.empty:
        drifted_count = 0
        trigger_drifted = 0
        trigger_total = 0
    else:
        drifted_count = int(summary["drifted"].sum())
        if has_trigger_col:
            trigger_total = int(summary["counts_toward_trigger"].sum())
            trigger_drifted = int(
                (summary["drifted"] & summary["counts_toward_trigger"]).sum()
            )
        else:
            trigger_total = len(summary)
            trigger_drifted = drifted_count
    total_features = len(summary)

    rows_html = []
    for row in summary.itertuples(index=False):
        ks_stat_str = f"{row.ks_statistic:.4f}" if pd.notna(row.ks_statistic) else "NaN"
        counts_flag = (
            bool(row.counts_toward_trigger)
            if has_trigger_col
            else _counts_toward_trigger(str(row.feature))
        )
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(row.feature))}</td>"
            f"<td>{ks_stat_str}</td>"
            f"<td>{row.ks_pvalue:.6g}</td>"
            f"<td>{row.psi:.4f}</td>"
            f"<td>{html.escape(str(bool(row.is_constant)))}</td>"
            f"<td>{row.nan_share_reference:.4f}</td>"
            f"<td>{row.nan_share_current:.4f}</td>"
            f"<td>{html.escape(str(bool(row.drifted)))}</td>"
            f"<td>{html.escape(str(counts_flag))}</td>"
            "</tr>"
        )

    ref_cutoff = html.escape(str(reference_meta.get("cutoff", "unknown")))
    ref_rows = html.escape(str(reference_meta.get("rows", "unknown")))
    cur_cutoff = html.escape(str(current_meta.get("cutoff", "unknown")))
    cur_rows = html.escape(str(current_meta.get("rows", "unknown")))

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Data Drift Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2937; }}
    h1 {{ margin-bottom: 0.5rem; }}
    .disclaimer {{ background: #f3f4f6; padding: 0.75rem 1rem; border-left: 4px solid #4b5563; margin: 1rem 0; }}
    .meta {{ margin: 1rem 0; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.5rem 0.75rem; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #f9fafb; }}
  </style>
</head>
<body>
  <h1>Feature Data Drift Report</h1>
  <p class="disclaimer">{html.escape(DISCLAIMER_TEXT)}</p>
  <p>{html.escape(TRIGGER_NOTE_TEXT)}</p>
  <div class="meta">
    <p><strong>Reference cutoff:</strong> {ref_cutoff} (rows: {ref_rows})</p>
    <p><strong>Current cutoff:</strong> {cur_cutoff} (rows: {cur_rows})</p>
    <p><strong>Thresholds:</strong> KS alpha = {alpha}, PSI threshold = {psi_threshold}</p>
    <p><strong>Trigger features drifted:</strong> {trigger_drifted} / {trigger_total}</p>
    <p><strong>All features drifted (diagnostic total):</strong> {drifted_count} / {total_features}</p>
  </div>
  <table>
    <thead>
      <tr>
        <th>feature</th>
        <th>ks_statistic</th>
        <th>ks_pvalue</th>
        <th>psi</th>
        <th>is_constant</th>
        <th>nan_share_reference</th>
        <th>nan_share_current</th>
        <th>drifted</th>
        <th>counts_toward_trigger</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    out.write_text(document, encoding="utf-8")
    return out


def write_drift_summary_json(
    summary: pd.DataFrame,
    reference_meta: Mapping[str, Any],
    current_meta: Mapping[str, Any],
    output_path: str | Path,
    alpha: float = 0.01,
    psi_threshold: float = 0.2,
) -> Path:
    """Serialize drift summary table and metadata to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    has_trigger_col = "counts_toward_trigger" in summary.columns
    if summary.empty:
        drifted_count = 0
        trigger_drifted = 0
        trigger_total = 0
    else:
        drifted_count = int(summary["drifted"].sum())
        if has_trigger_col:
            trigger_total = int(summary["counts_toward_trigger"].sum())
            trigger_drifted = int(
                (summary["drifted"] & summary["counts_toward_trigger"]).sum()
            )
        else:
            trigger_total = len(summary)
            trigger_drifted = drifted_count
    payload = {
        "disclaimer": DISCLAIMER_TEXT,
        "trigger_note": TRIGGER_NOTE_TEXT,
        "reference": dict(reference_meta),
        "current": dict(current_meta),
        "thresholds": {"alpha": alpha, "psi_threshold": psi_threshold},
        "total_features": len(summary),
        "drifted_count": drifted_count,
        "trigger_features_drifted": trigger_drifted,
        "trigger_features_total": trigger_total,
        "features": summary.to_dict(orient="records"),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out
