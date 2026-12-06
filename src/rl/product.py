"""Product selection rule for single-product RL inventory simulation."""

import pandas as pd


def _period_bounds(
    period_start: str | pd.Timestamp,
    period_end: str | pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_ts = pd.Timestamp(period_start)
    end_ts = pd.Timestamp(period_end)
    if end_ts == end_ts.normalize():
        end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return start_ts, end_ts


def _filter_paid_product_rows(
    transactions: pd.DataFrame,
    period_start: str | pd.Timestamp,
    period_end: str | pd.Timestamp,
) -> pd.DataFrame:
    start_ts, end_ts = _period_bounds(period_start, period_end)
    mask = (
        (~transactions["is_cancellation"])
        & (transactions["Quantity"] > 0)
        & (transactions["UnitPrice"] > 0)
        & (~transactions["is_non_product"])
        & (transactions["InvoiceDate"] >= start_ts)
        & (transactions["InvoiceDate"] <= end_ts)
    )
    return transactions.loc[mask].copy()


def choose_product(
    transactions: pd.DataFrame,
    period_start: str | pd.Timestamp,
    period_end: str | pd.Timestamp,
    min_share: float = 0.6,
) -> tuple[str, str, float, int]:
    """Select the eligible StockCode with highest total units above min_share of period days."""
    filtered = _filter_paid_product_rows(transactions, period_start, period_end)
    if filtered.empty:
        raise ValueError("No eligible product transactions found in the specified period.")

    start_day = pd.Timestamp(period_start).normalize()
    end_day = pd.Timestamp(period_end).normalize()
    total_days = (end_day - start_day).days + 1
    if total_days <= 0:
        raise ValueError("period_end must be on or after period_start.")

    filtered["stock_code"] = filtered["StockCode"].astype("str")
    filtered["day"] = filtered["InvoiceDate"].dt.normalize()

    grouped = filtered.groupby("stock_code", as_index=False).agg(
        sales_days=("day", "nunique"),
        total_units=("Quantity", "sum"),
    )
    grouped["sales_day_share"] = grouped["sales_days"] / float(total_days)
    eligible = grouped.loc[grouped["sales_day_share"] >= float(min_share)].copy()
    if eligible.empty:
        raise ValueError(
            f"No StockCode reached min_share={min_share} across {total_days} days."
        )

    eligible = eligible.sort_values(
        by=["total_units", "stock_code"],
        ascending=[False, True],
        kind="mergesort",
    )
    chosen = eligible.iloc[0]
    stock_code = str(chosen["stock_code"])
    share = float(chosen["sales_day_share"])
    total_units = int(chosen["total_units"])

    desc_series = (
        filtered.loc[filtered["stock_code"] == stock_code, "Description"]
        .dropna()
        .astype("str")
    )
    if desc_series.empty:
        description = ""
    else:
        counts = desc_series.value_counts()
        top_count = counts.iloc[0]
        top_descs = sorted(counts.loc[counts == top_count].index.tolist())
        description = str(top_descs[0])

    return stock_code, description, share, total_units


def median_unit_price(
    transactions: pd.DataFrame,
    stock_code: str,
    period_start: str | pd.Timestamp,
    period_end: str | pd.Timestamp,
) -> float:
    """Compute the median unit price of stock_code within [period_start, period_end]."""
    filtered = _filter_paid_product_rows(transactions, period_start, period_end)
    product_rows = filtered.loc[filtered["StockCode"].astype("str") == str(stock_code)]
    if product_rows.empty:
        raise ValueError(f"No rows for StockCode {stock_code!r} in the specified period.")
    return float(product_rows["UnitPrice"].median())
