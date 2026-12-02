"""Loading of UCI Online Retail data."""

from pathlib import Path

import pandas as pd
import yaml


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw workbook without modifying its contents."""
    return pd.read_excel(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cleaned transactions and adjustments using the configured rules.

    Keep the first exact duplicate and reset output indexes. Move negative-
    quantity rows without a C-prefixed InvoiceNo to adjustments. Add flags for
    cancellation, customer presence, zero price, and configured non-product
    codes or prefixes. A paid purchase is non-cancelled with positive quantity
    and price, a customer, and a product StockCode. Preserve all input values.
    """
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    deduplicated = df.drop_duplicates(keep="first")
    invoice_starts_c = (
        deduplicated["InvoiceNo"].astype("string").str.startswith("C", na=False)
    )
    adjustment_mask = (deduplicated["Quantity"] < 0) & ~invoice_starts_c
    adjustments = deduplicated.loc[adjustment_mask].reset_index(drop=True)
    transactions = deduplicated.loc[~adjustment_mask].copy().reset_index(drop=True)

    is_cancellation = (
        transactions["InvoiceNo"].astype("string").str.startswith("C", na=False)
    )
    has_customer = transactions["CustomerID"].notna()
    is_zero_price = transactions["UnitPrice"] == 0
    stock_codes = transactions["StockCode"].astype("string")
    non_product_prefixes = tuple(config["non_product_prefixes"])
    is_non_product = transactions["StockCode"].isin(config["non_product_codes"]) | (
        stock_codes.str.startswith(non_product_prefixes, na=False)
    )

    transactions["is_cancellation"] = is_cancellation
    transactions["has_customer"] = has_customer
    transactions["is_zero_price"] = is_zero_price
    transactions["is_non_product"] = is_non_product
    transactions["is_paid_purchase"] = (
        ~is_cancellation
        & (transactions["Quantity"] > 0)
        & (transactions["UnitPrice"] > 0)
        & has_customer
        & ~is_non_product
    )

    return transactions, adjustments
