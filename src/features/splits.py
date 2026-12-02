"""Time-based train, validation, and test splits."""

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from .rfm import build_customer_features
from .target import build_labels


def _read_config() -> dict:
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    with config_path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def build_panel(
    transactions: pd.DataFrame,
    cutoffs: Iterable[str | datetime | pd.Timestamp],
) -> pd.DataFrame:
    """Stack customer features and future-window labels for each cutoff."""
    horizon_days = int(_read_config()["horizon_days"])
    panels = []
    for cutoff in cutoffs:
        cutoff_timestamp = pd.Timestamp(cutoff)
        features = build_customer_features(transactions, cutoff_timestamp)
        labels = build_labels(transactions, cutoff_timestamp, horizon_days)
        panel = features.reset_index()
        panel.insert(1, "cutoff", cutoff_timestamp)
        panel["label"] = labels.reindex(features.index).to_numpy()
        panels.append(panel)

    if not panels:
        return pd.DataFrame(
            columns=[
                "CustomerID",
                "cutoff",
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
                "label",
            ]
        )
    return pd.concat(panels, ignore_index=True)


def split_panel(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Assign panel rows to train, validation, or test by configured cutoff."""
    configured_cutoffs = _read_config()["cutoffs"]
    split_cutoffs = {
        split_name: {pd.Timestamp(value) for value in values}
        for split_name, values in configured_cutoffs.items()
    }
    if set(split_cutoffs) != {"train", "validation", "test"}:
        raise ValueError("Config cutoffs must define train, validation, and test")

    all_cutoffs = [
        cutoff for cutoffs in split_cutoffs.values() for cutoff in cutoffs
    ]
    if len(all_cutoffs) != len(set(all_cutoffs)):
        raise ValueError("A cutoff cannot belong to more than one split")

    panel_cutoffs = pd.to_datetime(panel["cutoff"])
    unknown_cutoffs = set(panel_cutoffs.dropna().unique()) - set(all_cutoffs)
    if unknown_cutoffs or panel_cutoffs.isna().any():
        raise ValueError(f"Panel contains unconfigured cutoffs: {unknown_cutoffs}")

    return {
        split_name: panel.loc[panel_cutoffs.isin(cutoffs)].copy().reset_index(drop=True)
        for split_name, cutoffs in split_cutoffs.items()
    }
