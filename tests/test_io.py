"""Unit and integration tests for processed data I/O and manifest verification."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.io import read_processed, write_processed

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def _synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    transactions = pd.DataFrame(
        {
            "InvoiceNo": ["536365", "C536379"],
            "StockCode": ["85123A", "22423"],
            "Description": ["WHITE HANGING HEART", "REGENCY CAKESTAND"],
            "Quantity": [6, -1],
            "InvoiceDate": pd.to_datetime(
                ["2011-01-01 08:26:00", "2011-01-02 09:00:00"]
            ),
            "UnitPrice": [2.55, 12.75],
            "CustomerID": [17850.0, 17850.0],
            "Country": ["United Kingdom", "United Kingdom"],
            "is_cancellation": pd.Series([False, True], dtype="boolean"),
            "has_customer": [True, True],
            "is_zero_price": [False, False],
            "is_non_product": pd.Series([False, False], dtype="boolean"),
            "is_paid_purchase": pd.Series([True, False], dtype="boolean"),
        }
    )
    adjustments = pd.DataFrame(
        {
            "InvoiceNo": ["536545"],
            "StockCode": ["21134"],
            "Description": [None],
            "Quantity": [-1],
            "InvoiceDate": pd.to_datetime(["2011-01-03 10:00:00"]),
            "UnitPrice": [0.0],
            "CustomerID": [float("nan")],
            "Country": ["United Kingdom"],
        }
    )
    panel = pd.DataFrame(
        {
            "CustomerID": [12346.0, 17850.0],
            "cutoff": pd.to_datetime(["2011-05-09", "2011-05-09"]),
            "recency_days": [12.0, 5.0],
            "frequency": [1, 3],
            "monetary": [100.0, 250.5],
            "avg_order_value": [100.0, 83.5],
            "avg_items_per_order": [4.0, 6.0],
            "distinct_products": [2, 5],
            "tenure_days": [12.0, 30.0],
            "avg_days_between_purchases": [float("nan"), 10.0],
            "return_count": [0, 1],
            "return_share": [0.0, 0.25],
            "label": pd.Series([0, 1], dtype="int8"),
        }
    )
    return transactions, adjustments, panel


def test_round_trip(tmp_path: Path) -> None:
    tx, adj, panel = _synthetic_frames()
    write_processed(tx, adj, panel, tmp_path, metadata={"source": "synthetic"})
    read_tx, read_adj, read_panel, manifest = read_processed(tmp_path)

    pd.testing.assert_frame_equal(read_tx, tx)
    pd.testing.assert_frame_equal(read_adj, adj)
    pd.testing.assert_frame_equal(read_panel, panel)
    assert manifest["metadata"] == {"source": "synthetic"}


def test_hash_mismatch_raises(tmp_path: Path) -> None:
    tx, adj, panel = _synthetic_frames()
    write_processed(tx, adj, panel, tmp_path, metadata={})

    panel_path = tmp_path / "panel.parquet"
    content = bytearray(panel_path.read_bytes())
    content[0] ^= 0xFF
    panel_path.write_bytes(bytes(content))

    with pytest.raises(ValueError, match="panel.parquet"):
        read_processed(tmp_path)


def test_manifest_contains_commit_and_counts(tmp_path: Path) -> None:
    tx, adj, panel = _synthetic_frames()
    write_processed(tx, adj, panel, tmp_path, metadata={})
    _, _, _, manifest = read_processed(tmp_path)

    for key in ("commit", "row_counts", "sha256", "config"):
        assert key in manifest

    assert isinstance(manifest["commit"], str) and len(manifest["commit"]) >= 7
    assert manifest["row_counts"] == {
        "transactions": len(tx),
        "adjustments": len(adj),
        "panel": len(panel),
    }
    assert set(manifest["sha256"].keys()) == {
        "transactions.parquet",
        "adjustments.parquet",
        "panel.parquet",
    }
    for key in ("cutoffs", "horizon_days", "non_product_codes", "non_product_prefixes"):
        assert key in manifest["config"]


def test_processed_real_data_counts() -> None:
    manifest_path = PROCESSED_DIR / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("data/processed/manifest.json is not generated yet.")

    tx, adj, _, manifest = read_processed(PROCESSED_DIR)
    assert manifest["row_counts"]["adjustments"] == 1336
    assert len(adj) == 1336
    assert len(tx) + len(adj) == 536_641
