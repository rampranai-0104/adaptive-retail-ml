from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data.loading import clean, load_raw

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "Online Retail.xlsx"
CONFIG_PATH = REPO_ROOT / "config.yaml"


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    if not RAW_PATH.is_file():
        pytest.skip(f"Raw dataset required for cleaning tests is missing: {RAW_PATH}")
    return load_raw(RAW_PATH)


@pytest.fixture(scope="module")
def cleaning_result(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return clean(raw_df)


@pytest.fixture(scope="module")
def cleaning_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def test_raw_row_count(raw_df: pd.DataFrame) -> None:
    assert len(raw_df) == 541_909


def test_duplicates_removed(
    raw_df: pd.DataFrame,
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    transactions, adjustments = cleaning_result
    assert len(transactions) + len(adjustments) == 536_641


def test_adjustments_match_independent_count(
    raw_df: pd.DataFrame,
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, adjustments = cleaning_result
    deduplicated = raw_df.drop_duplicates()
    invoice_starts_c = (
        deduplicated["InvoiceNo"].astype("string").str.startswith("C", na=False)
    )
    expected_adjustments = (deduplicated["Quantity"] < 0) & ~invoice_starts_c
    assert len(adjustments) == int(expected_adjustments.sum())


def test_adjustments_all_negative_non_cancellation(
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, adjustments = cleaning_result
    invoice_starts_c = (
        adjustments["InvoiceNo"].astype("string").str.startswith("C", na=False)
    )
    assert adjustments["Quantity"].lt(0).all()
    assert (~invoice_starts_c).all()


def test_no_rows_lost_beyond_rules(
    raw_df: pd.DataFrame,
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    transactions, adjustments = cleaning_result
    deduplicated_count = len(raw_df.drop_duplicates())
    assert len(transactions) == deduplicated_count - len(adjustments)


def test_paid_purchase_rules(
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    transactions, _ = cleaning_result
    paid_purchases = transactions.loc[transactions["is_paid_purchase"]]
    assert paid_purchases["Quantity"].gt(0).all()
    assert paid_purchases["UnitPrice"].gt(0).all()
    assert paid_purchases["has_customer"].all()
    assert (~paid_purchases["is_cancellation"]).all()
    assert (~paid_purchases["is_non_product"]).all()


def test_zero_price_never_paid(
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    transactions, _ = cleaning_result
    assert not (transactions["is_zero_price"] & transactions["is_paid_purchase"]).any()


def test_non_product_flag(
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
    cleaning_config: dict,
) -> None:
    transactions, _ = cleaning_result
    exact_codes = transactions.loc[
        transactions["StockCode"].isin(cleaning_config["non_product_codes"])
    ]
    assert exact_codes["is_non_product"].all()

    stock_codes = transactions["StockCode"].astype("string")
    for prefix in cleaning_config["non_product_prefixes"]:
        prefixed_codes = transactions.loc[stock_codes.str.startswith(prefix, na=False)]
        assert prefixed_codes["is_non_product"].all()


def test_clean_is_deterministic(raw_df: pd.DataFrame) -> None:
    first_transactions, first_adjustments = clean(raw_df)
    second_transactions, second_adjustments = clean(raw_df)
    pd.testing.assert_frame_equal(first_transactions, second_transactions)
    pd.testing.assert_frame_equal(first_adjustments, second_adjustments)


def test_clean_does_not_mutate_input(raw_df: pd.DataFrame) -> None:
    original = raw_df.copy(deep=True)
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, original)


def test_gift_prefix_flagged() -> None:
    synthetic = pd.DataFrame(
        [
            {
                "InvoiceNo": "100",
                "StockCode": "gift_0001_10",
                "Description": "Gift voucher",
                "Quantity": 1,
                "InvoiceDate": pd.Timestamp("2011-01-01 10:00:00"),
                "UnitPrice": 5.0,
                "CustomerID": 1.0,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "101",
                "StockCode": "22139",
                "Description": "Traditional alphabet",
                "Quantity": 1,
                "InvoiceDate": pd.Timestamp("2011-01-01 11:00:00"),
                "UnitPrice": 2.0,
                "CustomerID": 1.0,
                "Country": "United Kingdom",
            },
        ]
    )
    transactions, _ = clean(synthetic)
    gift_row = transactions.loc[transactions["StockCode"] == "gift_0001_10"].iloc[0]
    product_row = transactions.loc[transactions["StockCode"] == "22139"].iloc[0]
    assert gift_row["is_non_product"]
    assert not product_row["is_non_product"]


def test_cancellation_never_paid() -> None:
    synthetic = pd.DataFrame(
        [
            {
                "InvoiceNo": "C123",
                "StockCode": "22139",
                "Description": "Traditional alphabet",
                "Quantity": -1,
                "InvoiceDate": pd.Timestamp("2011-01-01 10:00:00"),
                "UnitPrice": 2.0,
                "CustomerID": 1.0,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "123",
                "StockCode": "22139",
                "Description": "Traditional alphabet",
                "Quantity": 1,
                "InvoiceDate": pd.Timestamp("2011-01-01 10:00:00"),
                "UnitPrice": 2.0,
                "CustomerID": 1.0,
                "Country": "United Kingdom",
            },
        ]
    )
    transactions, _ = clean(synthetic)
    cancellation = transactions.loc[transactions["InvoiceNo"] == "C123"].iloc[0]
    purchase = transactions.loc[transactions["InvoiceNo"] == "123"].iloc[0]
    assert not cancellation["is_paid_purchase"]
    assert purchase["is_paid_purchase"]


def test_clean_empty_frame(raw_df: pd.DataFrame) -> None:
    empty_frame = raw_df.head(0).copy()
    transactions, adjustments = clean(empty_frame)
    assert isinstance(transactions, pd.DataFrame)
    assert isinstance(adjustments, pd.DataFrame)
    assert transactions.empty
    assert adjustments.empty


def test_transactions_plus_adjustments_equals_dedup_on_real_data(
    raw_df: pd.DataFrame,
    cleaning_result: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    transactions, adjustments = cleaning_result
    assert len(transactions) + len(adjustments) == 536_641
