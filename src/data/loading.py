"""Loading of UCI Online Retail data."""

from pathlib import Path

import pandas as pd


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw workbook without modifying its contents."""
    return pd.read_excel(path)
