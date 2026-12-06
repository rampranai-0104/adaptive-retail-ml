"""Daily product demand series, trailing means, and discretization helpers."""

import numpy as np
import pandas as pd

from .product import _filter_paid_product_rows


def daily_demand_series(
    transactions: pd.DataFrame,
    stock_code: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> pd.Series:
    """Return a daily demand Series indexed by calendar date with zeros for no-sale days."""
    filtered = _filter_paid_product_rows(transactions, start, end)
    product_rows = filtered.loc[filtered["StockCode"].astype("str") == str(stock_code)].copy()

    start_day = pd.Timestamp(start).normalize()
    end_day = pd.Timestamp(end).normalize()
    full_index = pd.date_range(start_day, end_day, freq="D")

    if product_rows.empty:
        return pd.Series(0, index=full_index, dtype="int64", name="demand")

    product_rows["day"] = product_rows["InvoiceDate"].dt.normalize()
    daily = product_rows.groupby("day")["Quantity"].sum()
    return daily.reindex(full_index, fill_value=0).astype("int64").rename("demand")


def trailing_mean_level(demand: pd.Series, window: int = 7) -> pd.Series:
    """Compute trailing window mean demand using strictly past days only."""
    if window <= 0:
        raise ValueError("window must be positive.")
    return (
        demand.astype(float)
        .shift(1)
        .rolling(window=window, min_periods=1)
        .mean()
        .fillna(0.0)
    )


def compute_tercile_edges(trailing_means: pd.Series | np.ndarray) -> tuple[float, float]:
    """Compute 33.3rd and 66.7th percentile edges from training trailing means."""
    arr = np.asarray(trailing_means, dtype=float)
    q33, q67 = np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0])
    return float(q33), float(q67)


def discretize_demand_level(value: float, edges: tuple[float, float]) -> int:
    """Map a trailing mean demand value into tercile 0 (low), 1 (mid), or 2 (high)."""
    q33, q67 = edges
    if value <= q33:
        return 0
    if value <= q67:
        return 1
    return 2


def build_action_set(mean_daily_demand: float) -> list[int]:
    """Construct the discrete order-quantity action set from training mean demand m."""
    multipliers = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    return sorted({round(mult * mean_daily_demand) for mult in multipliers})
