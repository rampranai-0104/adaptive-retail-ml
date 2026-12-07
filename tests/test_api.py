"""Unit and endpoint tests for the FastAPI serving app (synthetic artifacts only)."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.export import export_phase5_artifacts
from src.data.io import write_processed
from src.features.rfm import FEATURE_COLUMNS
from src.rl.baselines import sS_policy
from src.supervised.models import build_pipeline
from src.unsupervised.clustering import (
    SEGMENTATION_FEATURES,
    transform_segmentation_matrix,
)


def _synthetic_transactions() -> pd.DataFrame:
    rows = []
    # 24 customers before 2011-08-09: half low-spend single-order, half high-spend repeat
    for idx in range(1, 25):
        cid = float(1000 + idx)
        if idx <= 12:
            rows.append(
                {
                    "InvoiceNo": f"500{idx:03d}",
                    "StockCode": "20001",
                    "Description": "ITEM A",
                    "Quantity": 2 + (idx % 3),
                    "InvoiceDate": pd.Timestamp("2011-04-01 10:00:00")
                    + pd.Timedelta(days=idx * 2),
                    "UnitPrice": 2.0,
                    "CustomerID": cid,
                    "Country": "United Kingdom",
                    "is_cancellation": False,
                    "has_customer": True,
                    "is_zero_price": False,
                    "is_non_product": False,
                    "is_paid_purchase": True,
                }
            )
        else:
            for visit in range(4):
                rows.append(
                    {
                        "InvoiceNo": f"600{idx:03d}{visit}",
                        "StockCode": f"200{visit:02d}",
                        "Description": f"ITEM {visit}",
                        "Quantity": 10 + visit * 2 + (idx % 4),
                        "InvoiceDate": pd.Timestamp("2011-06-15 10:00:00")
                        + pd.Timedelta(days=visit * 10 + (idx % 5)),
                        "UnitPrice": 5.0 + visit,
                        "CustomerID": cid,
                        "Country": "United Kingdom",
                        "is_cancellation": False,
                        "has_customer": True,
                        "is_zero_price": False,
                        "is_non_product": False,
                        "is_paid_purchase": True,
                    }
                )
    return pd.DataFrame(rows)


def _valid_customer_payload(avg_days: float | None = 14.0) -> dict:
    return {
        "recency_days": 12.0,
        "frequency": 4,
        "monetary": 600.0,
        "avg_order_value": 150.0,
        "avg_items_per_order": 12.0,
        "distinct_products": 5,
        "tenure_days": 80.0,
        "avg_days_between_purchases": avg_days,
        "return_count": 0,
        "return_share": 0.0,
    }


@pytest.fixture()
def synthetic_models_dir(tmp_path: Path) -> Path:
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tx = _synthetic_transactions()
    adj = tx.head(0).drop(
        columns=[
            "is_cancellation",
            "has_customer",
            "is_zero_price",
            "is_non_product",
            "is_paid_purchase",
        ]
    )
    rng = np.random.default_rng(42)
    n_panel = 30
    panel = pd.DataFrame(
        {
            "CustomerID": np.arange(1, n_panel + 1, dtype=float),
            "cutoff": pd.Timestamp("2011-07-09"),
            "recency_days": rng.uniform(1.0, 90.0, size=n_panel),
            "frequency": rng.integers(1, 8, size=n_panel).astype(float),
            "monetary": rng.uniform(20.0, 800.0, size=n_panel),
            "avg_order_value": rng.uniform(10.0, 200.0, size=n_panel),
            "avg_items_per_order": rng.uniform(1.0, 15.0, size=n_panel),
            "distinct_products": rng.integers(1, 20, size=n_panel).astype(float),
            "tenure_days": rng.uniform(10.0, 150.0, size=n_panel),
            "avg_days_between_purchases": np.where(
                np.arange(n_panel) % 4 == 0, np.nan, rng.uniform(5.0, 30.0, size=n_panel)
            ),
            "return_count": rng.integers(0, 3, size=n_panel).astype(float),
            "return_share": rng.uniform(0.0, 0.2, size=n_panel),
            "label": pd.Series((np.arange(n_panel) % 2), dtype="int8"),
        }
    )
    write_processed(tx, adj, panel, processed_dir, metadata={"source": "synthetic"})

    log_cols = ["monetary", "frequency", "distinct_products", "return_count"]
    pipe = build_pipeline("logistic_unweighted", FEATURE_COLUMNS, log_cols, seed=42)
    pipe.fit(panel[FEATURE_COLUMNS], panel["label"].to_numpy(dtype=int))
    joblib.dump(pipe, models_dir / "final_model.joblib")

    (reports_dir / "phase4_selection.json").write_text(
        json.dumps(
            {
                "selected_candidate": "unweighted_raw",
                "base_model": "logistic_unweighted",
                "threshold": 0.17,
            }
        ),
        encoding="utf-8",
    )

    export_phase5_artifacts(processed_dir, models_dir, reports_dir)
    return models_dir


def test_health_reports_hashes(
    synthetic_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = json.loads(
        (synthetic_models_dir / "api_manifest.json").read_text(encoding="utf-8")
    )
    monkeypatch.delenv("SERVICE_COMMIT", raising=False)
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "unweighted_raw"
    assert body["artifacts"] == manifest["artifacts"]
    assert body["model_source_commit"] == manifest["commit"]
    assert body["service_commit"] == "unknown"
    assert "git_commit" not in body

    monkeypatch.setenv("SERVICE_COMMIT", "abc1234")
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp_env = client.get("/health")
    assert resp_env.status_code == 200
    assert resp_env.json()["service_commit"] == "abc1234"


def test_predict_valid_200(synthetic_models_dir: Path) -> None:
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post("/predict-repurchase", json=_valid_customer_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["label"], bool)
    assert body["model_name"] == "unweighted_raw"


def test_predict_matches_offline_model(synthetic_models_dir: Path) -> None:
    payload = _valid_customer_payload(avg_days=14.0)
    offline_model = joblib.load(synthetic_models_dir / "final_model.joblib")
    offline_df = pd.DataFrame([payload], columns=FEATURE_COLUMNS)
    expected_prob = float(offline_model.predict_proba(offline_df)[:, 1][0])

    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post("/predict-repurchase", json=payload)
    assert resp.status_code == 200
    assert resp.json()["probability"] == pytest.approx(expected_prob, abs=1e-12)


def test_predict_null_avg_days_allowed(synthetic_models_dir: Path) -> None:
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post(
            "/predict-repurchase",
            json=_valid_customer_payload(avg_days=None),
        )
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["probability"] <= 1.0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("frequency", -1),
        lambda d: d.pop("recency_days"),
        lambda d: d.__setitem__("unexpected_field", 1.0),
        lambda d: d.__setitem__("monetary", "not_a_number"),
        lambda d: d.__setitem__("monetary", "100.0"),
    ],
)
def test_predict_invalid_422(synthetic_models_dir: Path, mutator) -> None:
    payload = _valid_customer_payload()
    mutator(payload)
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post("/predict-repurchase", json=payload)
    assert resp.status_code == 422


def test_segment_valid_200_and_matches_saved_model(synthetic_models_dir: Path) -> None:
    payload = {k: _valid_customer_payload()[k] for k in SEGMENTATION_FEATURES}
    manifest = json.loads(
        (synthetic_models_dir / "api_manifest.json").read_text(encoding="utf-8")
    )
    scaler = joblib.load(synthetic_models_dir / "segmentation_scaler.joblib")
    kmeans = joblib.load(synthetic_models_dir / "segmentation_kmeans.joblib")
    scaled = transform_segmentation_matrix(pd.DataFrame([payload]), scaler)
    raw_id = int(kmeans.predict(scaled)[0])
    expected_id = manifest["kmeans_label_map"][str(raw_id)]
    expected_name = manifest["segment_names"][str(expected_id)]

    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post("/segment", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["cluster_id"] == expected_id
    assert body["cluster_name"] == expected_name


def test_anomaly_flag_uses_stored_threshold(synthetic_models_dir: Path) -> None:
    manifest = json.loads(
        (synthetic_models_dir / "api_manifest.json").read_text(encoding="utf-8")
    )
    threshold = float(manifest["anomaly_threshold"])
    extreme_payload = {
        "recency_days": 500.0,
        "frequency": 200,
        "monetary": 500000.0,
        "avg_order_value": 2500.0,
        "avg_items_per_order": 500.0,
        "distinct_products": 500,
        "tenure_days": 500.0,
        "avg_days_between_purchases": 1.0,
        "return_count": 50,
        "return_share": 0.9,
    }
    typical_payload = {
        "recency_days": 15.0,
        "frequency": 4,
        "monetary": 300.0,
        "avg_order_value": 75.0,
        "avg_items_per_order": 14.0,
        "distinct_products": 4,
        "tenure_days": 45.0,
        "avg_days_between_purchases": 10.0,
        "return_count": 0,
        "return_share": 0.0,
    }
    with TestClient(create_app(synthetic_models_dir)) as client:
        r_ext = client.post("/anomaly-score", json=extreme_payload)
        r_typ = client.post("/anomaly-score", json=typical_payload)

    assert r_ext.status_code == 200 and r_typ.status_code == 200
    for r in (r_ext.json(), r_typ.json()):
        assert r["threshold"] == pytest.approx(threshold)
        assert r["is_anomaly"] is (r["score"] > threshold)
        assert "fraud" not in json.dumps(r).lower()
        assert "unusual behavior" in r["label"].lower()


def test_reorder_matches_sS_policy(synthetic_models_dir: Path) -> None:
    manifest = json.loads(
        (synthetic_models_dir / "api_manifest.json").read_text(encoding="utf-8")
    )
    s_val = int(manifest["reorder"]["s"])
    S_val = int(manifest["reorder"]["S"])
    policy_fn = sS_policy(s_val, S_val)

    with TestClient(create_app(synthetic_models_dir)) as client:
        for on_hand_stock in (s_val - 50, s_val, s_val + 1):
            expected_qty = int(policy_fn(SimpleNamespace(stock=on_hand_stock, pipeline=[])))
            resp = client.post(
                "/reorder-recommendation", json={"on_hand_stock": on_hand_stock}
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["order_quantity"] == expected_qty
            assert body["s"] == s_val
            assert body["S"] == S_val
            assert body["policy"] == "sS_baseline"
            assert body["product"] == "85099B"
            assert body["evidence"] == "weak"
            assert "lead time" in body["note"].lower()


def test_reorder_negative_on_hand_stock_422(synthetic_models_dir: Path) -> None:
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post("/reorder-recommendation", json={"on_hand_stock": -5})
    assert resp.status_code == 422


def test_startup_fails_on_hash_mismatch(
    synthetic_models_dir: Path, tmp_path: Path
) -> None:
    tampered_dir = tmp_path / "tampered_models"
    shutil.copytree(synthetic_models_dir, tampered_dir)
    target = tampered_dir / "segmentation_kmeans.joblib"
    raw = bytearray(target.read_bytes())
    raw[0] ^= 0xFF
    target.write_bytes(bytes(raw))

    with (
        pytest.raises(RuntimeError, match="segmentation_kmeans.joblib"),
        TestClient(create_app(tampered_dir)),
    ):
        pass


def test_no_learned_policy_in_response(synthetic_models_dir: Path) -> None:
    with TestClient(create_app(synthetic_models_dir)) as client:
        resp = client.post("/reorder-recommendation", json={"on_hand_stock": 100})
    assert resp.status_code == 200
    keys = {k.lower() for k in resp.json()}
    for forbidden in ("q_table", "q_learning", "sarsa", "learned_policy"):
        assert forbidden not in keys
