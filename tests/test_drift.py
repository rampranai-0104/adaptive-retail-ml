"""Unit tests for SciPy data-drift checks and HTML report writer."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.monitoring.drift import (
    DISCLAIMER_TEXT,
    FEATURES,
    TRIGGER_NOTE_TEXT,
    ks_test_per_feature,
    load_drift_inputs,
    positive_rate_drift,
    predicted_probability_drift,
    psi,
    summarise_drift,
    write_drift_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_refuses_test_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_read(*args: object, **kwargs: object) -> object:
        raise AssertionError("Parquet reader should not be called for disallowed cutoffs")

    monkeypatch.setattr(pq, "read_table", _fail_read)
    config = {
        "cutoffs": {
            "train": ["2011-05-09", "2011-06-09", "2011-07-09"],
            "validation": ["2011-08-09"],
            "test": ["2011-10-09"],
        }
    }
    dummy_panel = tmp_path / "panel.parquet"

    with pytest.raises(ValueError):
        load_drift_inputs(dummy_panel, "2011-08-09", "2011-10-09", config)

    with pytest.raises(ValueError):
        load_drift_inputs(dummy_panel, "2011-10-09", "2011-05-09", config)


def test_ks_detects_shift() -> None:
    """Verify shifted feature flags drift and updates trigger count for B2 dict return.

    Updated from scalar count to the B2 trigger_counts dict because summarise_drift
    now excludes time indicators and duplicate non-representatives from trigger counts.
    """
    rng = np.random.default_rng(42)
    ref = pd.DataFrame(
        {
            "shifted": rng.normal(loc=0.0, scale=1.0, size=500),
            "unshifted": rng.normal(loc=10.0, scale=2.0, size=500),
        }
    )
    cur = pd.DataFrame(
        {
            "shifted": rng.normal(loc=5.0, scale=1.0, size=500),
            "unshifted": rng.normal(loc=10.0, scale=2.0, size=500),
        }
    )

    summary, counts = summarise_drift(ref, cur, alpha=0.01, psi_threshold=0.2)
    by_feature = summary.set_index("feature")
    assert bool(by_feature.loc["shifted", "drifted"]) is True
    assert bool(by_feature.loc["unshifted", "drifted"]) is False
    assert counts["trigger_features_drifted"] == 1
    assert counts["trigger_features_total"] == 2


def test_psi_zero_for_identical() -> None:
    rng = np.random.default_rng(7)
    sample = pd.Series(rng.normal(size=1000))
    psi_val, is_constant = psi(sample, sample.copy())
    assert is_constant is False
    assert psi_val == pytest.approx(0.0, abs=1e-12)


def test_psi_constant_feature() -> None:
    ref = pd.Series([3.0] * 100)
    cur = pd.Series([3.0] * 50 + [5.0] * 50)
    psi_val, is_constant = psi(ref, cur)
    assert is_constant is True
    assert psi_val == 0.0


def test_nan_share_reported() -> None:
    ref = pd.DataFrame({"feat": [1.0, 2.0, np.nan, 4.0]})
    cur = pd.DataFrame({"feat": [1.0, np.nan, np.nan, 4.0, 5.0]})
    res = ks_test_per_feature(ref, cur).set_index("feature")
    assert res.loc["feat", "nan_share_reference"] == pytest.approx(0.25)
    assert res.loc["feat", "nan_share_current"] == pytest.approx(0.4)


def test_html_written_and_contains_disclaimer(tmp_path: Path) -> None:
    summary = pd.DataFrame(
        [
            {
                "feature": "recency_days",
                "ks_statistic": 0.1,
                "ks_pvalue": 0.05,
                "psi": 0.02,
                "is_constant": False,
                "nan_share_reference": 0.0,
                "nan_share_current": 0.0,
                "drifted": False,
                "counts_toward_trigger": False,
            }
        ]
    )
    out_path = tmp_path / "drift.html"
    written = write_drift_report(
        summary,
        {"cutoff": "2011-08-09", "rows": 100},
        {"cutoff": "2011-05-09", "rows": 80},
        out_path,
    )
    assert written.is_file()
    content = written.read_text(encoding="utf-8")
    assert len(content) > 0
    assert DISCLAIMER_TEXT in content
    assert TRIGGER_NOTE_TEXT in content
    assert "counts_toward_trigger" in content
    assert "2011-08-09" in content
    assert "2011-05-09" in content


def test_feature_list_matches_manifest() -> None:
    manifest_path = REPO_ROOT / "models" / "api_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("models/api_manifest.json is absent")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert FEATURES == manifest["features"]["supervised"]


def _synthetic_ten_feature_pair(
    rng: np.random.Generator, size: int = 400
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref_data = {feat: rng.normal(loc=10.0, scale=1.0, size=size) for feat in FEATURES}
    cur_data = {feat: rng.normal(loc=10.0, scale=1.0, size=size) for feat in FEATURES}
    return pd.DataFrame(ref_data), pd.DataFrame(cur_data)


def test_tenure_excluded_from_trigger_count() -> None:
    rng = np.random.default_rng(101)
    ref, cur = _synthetic_ten_feature_pair(rng)
    cur["tenure_days"] = ref["tenure_days"] + 50.0

    summary, counts = summarise_drift(ref, cur)
    by_feature = summary.set_index("feature")
    assert bool(by_feature.loc["tenure_days", "drifted"]) is True
    assert bool(by_feature.loc["tenure_days", "counts_toward_trigger"]) is False
    assert counts["trigger_features_drifted"] == 0


def test_duplicate_pair_counts_once() -> None:
    rng = np.random.default_rng(202)
    ref, cur = _synthetic_ten_feature_pair(rng)
    cur["return_count"] = ref["return_count"] + 20.0
    cur["return_share"] = ref["return_share"] + 20.0

    summary, counts = summarise_drift(ref, cur)
    by_feature = summary.set_index("feature")
    assert bool(by_feature.loc["return_count", "drifted"]) is True
    assert bool(by_feature.loc["return_share", "drifted"]) is True
    assert bool(by_feature.loc["return_count", "counts_toward_trigger"]) is True
    assert bool(by_feature.loc["return_share", "counts_toward_trigger"]) is False
    assert counts["trigger_features_drifted"] == 1


def test_trigger_total_is_eight() -> None:
    rng = np.random.default_rng(303)
    ref, cur = _synthetic_ten_feature_pair(rng)
    summary, counts = summarise_drift(ref, cur)
    assert len(summary) == 10
    assert counts["trigger_features_total"] == 8


def test_predicted_probability_drift_detects_shift() -> None:
    rng = np.random.default_rng(404)
    ref_probs = rng.beta(a=2.0, b=8.0, size=500)
    cur_probs = rng.beta(a=5.0, b=5.0, size=500)
    res = predicted_probability_drift(ref_probs, cur_probs)
    assert res["ks_pvalue"] < 0.01
    assert res["mean_difference"] > 0.0


def test_positive_rate_drift_zero_for_equal_rates() -> None:
    res = positive_rate_drift(0.25, 0.25, 1000, 1200)
    assert res["rate_difference"] == 0.0
    assert res["z_statistic"] == 0.0


def test_positive_rate_drift_nonzero() -> None:
    res = positive_rate_drift(0.20, 0.30, 3000, 3000)
    assert res["rate_difference"] == pytest.approx(-0.10)
    assert res["z_statistic"] < 0.0
