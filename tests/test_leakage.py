"""Leakage tests: feature timestamps before cutoff."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data.loading import clean, load_raw
from src.features.rfm import build_customer_features
from src.features.splits import build_panel, split_panel
from src.features.target import build_labels

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "Online Retail.xlsx"
CONFIG_PATH = REPO_ROOT / "config.yaml"
FEATURE_CUTOFF = pd.Timestamp("2011-05-09")


def _transaction(
    invoice_no: str,
    stock_code: str,
    quantity: int,
    invoice_date: str,
    unit_price: float,
    customer_id: int,
) -> dict:
    is_cancellation = invoice_no.startswith("C")
    has_customer = customer_id is not None
    is_zero_price = unit_price == 0
    is_non_product = False
    return {
        "InvoiceNo": invoice_no,
        "StockCode": stock_code,
        "Description": f"Product {stock_code}",
        "Quantity": quantity,
        "InvoiceDate": pd.Timestamp(invoice_date),
        "UnitPrice": unit_price,
        "CustomerID": customer_id,
        "Country": "United Kingdom",
        "is_cancellation": is_cancellation,
        "has_customer": has_customer,
        "is_zero_price": is_zero_price,
        "is_non_product": is_non_product,
        "is_paid_purchase": (
            not is_cancellation
            and quantity > 0
            and unit_price > 0
            and has_customer
            and not is_non_product
        ),
    }


@pytest.fixture(scope="module")
def synthetic_transactions() -> pd.DataFrame:
    rows = [
        _transaction("100", "22139", 2, "2011-04-29 12:00:00", 10.0, 101),
        _transaction("101", "22140", 1, "2011-05-04 06:00:00", 20.0, 101),
        _transaction("101", "22141", 2, "2011-05-04 07:00:00", 5.0, 101),
        _transaction("C101", "22140", -1, "2011-05-06 09:00:00", 20.0, 101),
        _transaction("102", "22139", 1, "2011-05-10 12:00:00", 10.0, 101),
        _transaction("C102", "22139", -1, "2011-05-11 12:00:00", 10.0, 101),
        _transaction("103", "22139", 1, "2011-06-12 12:00:00", 10.0, 101),
        _transaction("104", "22139", 1, "2011-07-12 12:00:00", 10.0, 101),
        _transaction("105", "22139", 1, "2011-08-12 12:00:00", 10.0, 101),
        _transaction("106", "22139", 1, "2011-10-12 12:00:00", 10.0, 101),
        _transaction("200", "22139", 1, "2011-04-30 00:00:00", 3.0, 202),
        _transaction("201", "22139", 1, "2011-06-15 12:00:00", 3.0, 202),
        _transaction("300", "22139", 1, "2011-05-15 12:00:00", 4.0, 303),
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def configured_cutoffs() -> list[str]:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    return [
        cutoff
        for split_name in ("train", "validation", "test")
        for cutoff in config["cutoffs"][split_name]
    ]


@pytest.fixture(scope="module")
def real_transactions() -> pd.DataFrame:
    if not RAW_PATH.is_file():
        pytest.skip(f"Raw dataset required for leakage tests is missing: {RAW_PATH}")
    raw = load_raw(RAW_PATH)
    transactions, _ = clean(raw)
    return transactions


def test_synthetic_feature_and_label_values(
    synthetic_transactions: pd.DataFrame,
) -> None:
    features = build_customer_features(synthetic_transactions, FEATURE_CUTOFF)
    customer = features.loc[101]
    assert customer["recency_days"] == pytest.approx(4 + 17 / 24)
    assert customer["frequency"] == 2
    assert customer["monetary"] == pytest.approx(50.0)
    assert customer["avg_order_value"] == pytest.approx(25.0)
    assert customer["avg_items_per_order"] == pytest.approx(2.5)
    assert customer["distinct_products"] == 3
    assert customer["tenure_days"] == pytest.approx(9.5)
    assert customer["avg_days_between_purchases"] == pytest.approx(5.0)
    assert customer["return_count"] == 1
    assert customer["return_share"] == pytest.approx(1 / 3)

    labels = build_labels(synthetic_transactions, FEATURE_CUTOFF)
    assert labels.index.equals(features.index)
    assert labels.loc[101] == 1
    assert labels.loc[202] == 0
    assert 303 not in labels.index


def test_features_use_only_past_rows(
    synthetic_transactions: pd.DataFrame,
    configured_cutoffs: list[str],
) -> None:
    panel = build_panel(synthetic_transactions, configured_cutoffs)
    for cutoff in panel["cutoff"].drop_duplicates():
        expected = build_customer_features(synthetic_transactions, cutoff)
        changed = synthetic_transactions.copy(deep=True)
        future_mask = changed["InvoiceDate"] >= cutoff
        changed.loc[future_mask, "Quantity"] *= 1000
        actual = build_customer_features(changed, cutoff)
        pd.testing.assert_frame_equal(actual, expected)


def test_label_window_is_future(
    synthetic_transactions: pd.DataFrame,
    configured_cutoffs: list[str],
) -> None:
    for cutoff in configured_cutoffs:
        cutoff_timestamp = pd.Timestamp(cutoff)
        expected = build_labels(synthetic_transactions, cutoff_timestamp)
        changed = synthetic_transactions.copy(deep=True)
        past_mask = changed["InvoiceDate"] < cutoff_timestamp
        changed.loc[past_mask, "Quantity"] *= 1000
        actual = build_labels(changed, cutoff_timestamp)
        pd.testing.assert_series_equal(actual, expected)

        horizon_end = cutoff_timestamp + pd.Timedelta(days=30)
        for customer_id in actual.index[actual == 1]:
            has_future_purchase = (
                synthetic_transactions["CustomerID"].eq(customer_id)
                & synthetic_transactions["is_paid_purchase"]
                & synthetic_transactions["InvoiceDate"].ge(cutoff_timestamp)
                & synthetic_transactions["InvoiceDate"].lt(horizon_end)
            ).any()
            assert has_future_purchase


def test_split_by_cutoff_not_customer(
    synthetic_transactions: pd.DataFrame,
    configured_cutoffs: list[str],
) -> None:
    panel = build_panel(synthetic_transactions, configured_cutoffs)
    splits = split_panel(panel)
    assert set(splits) == {"train", "validation", "test"}

    cutoffs_by_split = {
        split_name: set(split["cutoff"].unique())
        for split_name, split in splits.items()
    }
    for left_name, left_cutoffs in cutoffs_by_split.items():
        for right_name, right_cutoffs in cutoffs_by_split.items():
            if left_name != right_name:
                assert left_cutoffs.isdisjoint(right_cutoffs)

    for left_name, left_panel in splits.items():
        for right_name, right_panel in splits.items():
            if left_name == right_name:
                continue
            shared_customers = set(left_panel["CustomerID"]) & set(
                right_panel["CustomerID"]
            )
            for customer_id in shared_customers:
                left_customer_cutoffs = set(
                    left_panel.loc[
                        left_panel["CustomerID"] == customer_id, "cutoff"
                    ]
                )
                right_customer_cutoffs = set(
                    right_panel.loc[
                        right_panel["CustomerID"] == customer_id, "cutoff"
                    ]
                )
                assert left_customer_cutoffs.isdisjoint(right_customer_cutoffs)


def test_leakage_detector_catches_bug(
    synthetic_transactions: pd.DataFrame,
) -> None:
    def deliberately_leaky_features(
        transactions: pd.DataFrame, cutoff: pd.Timestamp
    ) -> pd.DataFrame:
        del cutoff
        paid = transactions.loc[transactions["is_paid_purchase"]].copy()
        paid["revenue"] = paid["Quantity"] * paid["UnitPrice"]
        return paid.groupby("CustomerID")[["revenue"]].sum()

    changed = synthetic_transactions.copy(deep=True)
    changed.loc[
        changed["InvoiceDate"] >= FEATURE_CUTOFF, "Quantity"
    ] *= 1000
    expected = deliberately_leaky_features(
        synthetic_transactions, FEATURE_CUTOFF
    )
    actual = deliberately_leaky_features(changed, FEATURE_CUTOFF)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(actual, expected)


def test_eligibility_excludes_never_purchased(
    synthetic_transactions: pd.DataFrame,
) -> None:
    panel = build_panel(synthetic_transactions, [FEATURE_CUTOFF])
    cutoff_panel = panel.loc[panel["cutoff"] == FEATURE_CUTOFF]
    assert 303 not in set(cutoff_panel["CustomerID"])


def test_real_data_panel_builds_all_five_cutoffs(
    real_transactions: pd.DataFrame,
    configured_cutoffs: list[str],
) -> None:
    panel = build_panel(real_transactions, configured_cutoffs)
    expected_cutoffs = {pd.Timestamp(cutoff) for cutoff in configured_cutoffs}
    assert set(pd.to_datetime(panel["cutoff"]).unique()) == expected_cutoffs
    assert set(panel["label"].unique()) <= {0, 1}
