"""Startup artifact loading and SHA-256 verification for the serving API."""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

REQUIRED_ARTIFACTS = (
    "final_model.joblib",
    "segmentation_scaler.joblib",
    "segmentation_kmeans.joblib",
    "isolation_forest.joblib",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_artifacts(models_dir: str | Path) -> dict[str, Any]:
    """Load api_manifest.json, verify every artifact SHA-256, and load serialized models."""
    base = Path(models_dir)
    manifest_path = base / "api_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing serving manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hashes = manifest.get("artifacts", {})
    loaded: dict[str, Any] = {}

    for filename in REQUIRED_ARTIFACTS:
        file_path = base / filename
        if not file_path.is_file():
            raise RuntimeError(f"Missing serving artifact {filename}: {file_path}")
        expected = expected_hashes.get(filename)
        actual = sha256_file(file_path)
        if expected != actual:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
            )
        loaded[filename] = joblib.load(file_path)

    return {
        "manifest": manifest,
        "final_model": loaded["final_model.joblib"],
        "segmentation_scaler": loaded["segmentation_scaler.joblib"],
        "segmentation_kmeans": loaded["segmentation_kmeans.joblib"],
        "isolation_forest": loaded["isolation_forest.joblib"],
    }
