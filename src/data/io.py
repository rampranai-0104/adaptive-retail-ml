"""Deterministic Parquet I/O and manifest verification for processed datasets."""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_PARQUET_FILES = (
    ("transactions", "transactions.parquet"),
    ("adjustments", "adjustments.parquet"),
    ("panel", "panel.parquet"),
)
_TX_SORT_PRIORITY = (
    "InvoiceDate",
    "InvoiceNo",
    "StockCode",
    "CustomerID",
    "Quantity",
    "UnitPrice",
    "Description",
    "Country",
)
_PANEL_SORT_PRIORITY = ("cutoff", "CustomerID")
_CONFIG_KEYS = (
    "cutoffs",
    "horizon_days",
    "non_product_codes",
    "non_product_prefixes",
)


def _normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce mixed-type object columns to str dtype for deterministic sort and Parquet."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            non_null = out[col].dropna()
            if len({type(val) for val in non_null}) > 1:
                out[col] = out[col].astype("str")
    return out


def _sort_deterministically(df: pd.DataFrame, priority_cols: tuple[str, ...]) -> pd.DataFrame:
    """Sort rows by priority columns then remaining columns and reset index."""
    if df.empty:
        return df.reset_index(drop=True)
    sort_cols = [c for c in priority_cols if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in sort_cols]
    key_cols = sort_cols + remaining_cols
    return df.sort_values(by=key_cols, kind="mergesort", na_position="last").reset_index(
        drop=True
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest_config() -> dict[str, Any]:
    config_path = REPO_ROOT / "config.yaml"
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    return {key: config[key] for key in _CONFIG_KEYS}


def _git_commit_hash() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()


def write_processed(
    transactions: pd.DataFrame,
    adjustments: pd.DataFrame,
    panel: pd.DataFrame,
    out_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write sorted Parquet tables and a SHA-256 manifest to out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prepared = {
        "transactions": _sort_deterministically(
            _normalize_object_columns(transactions), _TX_SORT_PRIORITY
        ),
        "adjustments": _sort_deterministically(
            _normalize_object_columns(adjustments), _TX_SORT_PRIORITY
        ),
        "panel": _sort_deterministically(
            _normalize_object_columns(panel), _PANEL_SORT_PRIORITY
        ),
    }

    row_counts: dict[str, int] = {}
    columns: dict[str, list[str]] = {}
    sha256: dict[str, str] = {}

    for key, filename in _PARQUET_FILES:
        frame = prepared[key]
        file_path = out_path / filename
        table = pa.Table.from_pandas(frame, preserve_index=False)
        pq.write_table(table, file_path)
        row_counts[key] = len(frame)
        columns[key] = [str(col) for col in frame.columns]
        sha256[filename] = _sha256_file(file_path)

    manifest: dict[str, Any] = {
        "commit": _git_commit_hash(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "row_counts": row_counts,
        "columns": columns,
        "config": _read_manifest_config(),
        "sha256": sha256,
    }
    if metadata is not None:
        manifest["metadata"] = metadata

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def read_processed(
    processed_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read processed Parquet tables and manifest after verifying SHA-256 hashes."""
    base_dir = Path(processed_dir)
    manifest_path = base_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hashes = manifest.get("sha256", {})

    frames: dict[str, pd.DataFrame] = {}
    for key, filename in _PARQUET_FILES:
        file_path = base_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing processed file: {file_path}")
        expected_hash = expected_hashes.get(filename)
        actual_hash = _sha256_file(file_path)
        if expected_hash != actual_hash:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}"
            )
        frames[key] = pq.read_table(file_path).to_pandas()

    return frames["transactions"], frames["adjustments"], frames["panel"], manifest
