"""Repurchase label creation from the target window."""

from datetime import datetime

import pandas as pd

from .rfm import build_customer_features


def build_labels(
    transactions: pd.DataFrame,
    cutoff: str | datetime | pd.Timestamp,
    horizon_days: int = 30,
) -> pd.Series:
    """Label eligible customers with paid purchases in the future window."""
    cutoff_timestamp = pd.Timestamp(cutoff)
    eligible_customers = build_customer_features(transactions, cutoff_timestamp).index
    labels = pd.Series(0, index=eligible_customers, dtype="int8", name="label")
    if labels.empty:
        return labels

    horizon_end = cutoff_timestamp + pd.Timedelta(days=horizon_days)
    future_paid = transactions.loc[
        transactions["is_paid_purchase"]
        & transactions["InvoiceDate"].ge(cutoff_timestamp)
        & transactions["InvoiceDate"].lt(horizon_end)
        & transactions["CustomerID"].isin(eligible_customers)
    ]
    purchasers = future_paid["CustomerID"].dropna().unique()
    labels.loc[labels.index.isin(purchasers)] = 1
    return labels
