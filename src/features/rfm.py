"""RFM and customer feature building using past data only."""

from datetime import datetime

import pandas as pd

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "avg_items_per_order",
    "distinct_products",
    "tenure_days",
    "avg_days_between_purchases",
    "return_count",
    "return_share",
]


def build_customer_features(
    transactions: pd.DataFrame, cutoff: str | datetime | pd.Timestamp
) -> pd.DataFrame:
    """Build customer features from paid purchases and returns before cutoff only."""
    cutoff_timestamp = pd.Timestamp(cutoff)
    past_paid = transactions.loc[
        transactions["is_paid_purchase"]
        & transactions["InvoiceDate"].lt(cutoff_timestamp)
    ].copy()
    if past_paid.empty:
        return pd.DataFrame(
            columns=FEATURE_COLUMNS,
            index=pd.Index([], name="CustomerID"),
        )

    past_returns = transactions.loc[
        transactions["is_cancellation"]
        & transactions["has_customer"]
        & transactions["InvoiceDate"].lt(cutoff_timestamp)
    ]
    return_counts = past_returns.groupby("CustomerID", sort=False).size()

    feature_rows = []
    for customer_id, customer_purchases in past_paid.groupby("CustomerID", sort=False):
        if not customer_purchases["InvoiceDate"].lt(cutoff_timestamp).any():
            raise ValueError(
                f"Customer {customer_id!r} has no purchases before {cutoff_timestamp}"
            )

        invoice_dates = customer_purchases["InvoiceDate"]
        frequency = int(customer_purchases["InvoiceNo"].nunique())
        monetary = float(
            (customer_purchases["Quantity"] * customer_purchases["UnitPrice"]).sum()
        )
        total_quantity = customer_purchases["Quantity"].sum()
        purchase_days = (
            invoice_dates.dt.normalize().drop_duplicates().sort_values()
        )
        day_gaps = purchase_days.diff().dropna().dt.total_seconds().div(86_400)
        avg_days_between = float(day_gaps.mean()) if not day_gaps.empty else float("nan")
        return_count = int(return_counts.get(customer_id, 0))

        feature_rows.append(
            {
                "CustomerID": customer_id,
                "recency_days": (
                    cutoff_timestamp - invoice_dates.max()
                ).total_seconds()
                / 86_400,
                "frequency": frequency,
                "monetary": monetary,
                "avg_order_value": monetary / frequency if frequency else float("nan"),
                "avg_items_per_order": total_quantity / frequency
                if frequency
                else float("nan"),
                "distinct_products": int(customer_purchases["StockCode"].nunique()),
                "tenure_days": (
                    cutoff_timestamp - invoice_dates.min()
                ).total_seconds()
                / 86_400,
                "avg_days_between_purchases": avg_days_between,
                "return_count": return_count,
                "return_share": return_count / (frequency + return_count),
            }
        )

    features = pd.DataFrame(feature_rows).set_index("CustomerID")
    features.index.name = "CustomerID"
    return features.loc[:, FEATURE_COLUMNS]
