"""Export Phase 5 unsupervised models and build models/api_manifest.json."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline

from src.data.io import read_processed
from src.features.rfm import FEATURE_COLUMNS, build_customer_features
from src.supervised.models import build_pipeline
from src.unsupervised.anomalies import fit_isolation_forest
from src.unsupervised.clustering import (
    SEGMENTATION_FEATURES,
    _fit_kmeans,
    prepare_segmentation_matrix,
)

from .artifacts import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SEGMENT_NAMES = {
    "0": "Single-Order / Lower-Spend Buyers",
    "1": "Recent High-Value Repeat Buyers",
}


def _resolve_report_file(reports_dir: Path, filename: str) -> Path | None:
    for candidate in (reports_dir / "tables" / filename, reports_dir / filename):
        if candidate.is_file():
            return candidate
    return None


def _git_commit_hash(path: str | None = None) -> str:
    try:
        cmd = ["git", "rev-parse", "HEAD"] if path is None else [
            "git",
            "log",
            "-n",
            "1",
            "--format=%H",
            "--",
            path,
        ]
        out = subprocess.check_output(cmd, cwd=REPO_ROOT, text=True).strip()
        return out or "unknown"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def _infer_kmeans_mapping(
    raw_labels: np.ndarray,
    ref_df: pd.DataFrame,
    segments_path: Path | None,
) -> dict[str, int]:
    if segments_path is not None:
        stored = pd.read_csv(segments_path)
        if len(stored) == len(ref_df):
            stored_aligned = (
                stored.set_index("CustomerID")
                .reindex(ref_df.index)["cluster"]
                .to_numpy(dtype=int)
            )
            direct = int(np.sum(raw_labels == stored_aligned))
            flipped = int(np.sum((1 - raw_labels) == stored_aligned))
            if flipped > direct:
                return {"0": 1, "1": 0}
            return {"0": 0, "1": 1}

    med0 = float(ref_df.loc[raw_labels == 0, "monetary"].median()) if (raw_labels == 0).any() else 0.0
    med1 = float(ref_df.loc[raw_labels == 1, "monetary"].median()) if (raw_labels == 1).any() else 0.0
    if med0 > med1:
        return {"0": 1, "1": 0}
    return {"0": 0, "1": 1}


def export_phase5_artifacts(
    processed_dir: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit and export Phase 5 segmentation and anomaly artifacts and api_manifest.json."""
    proc_path = Path(processed_dir)
    out_models = Path(models_dir)
    rep_path = Path(reports_dir)
    out_models.mkdir(parents=True, exist_ok=True)

    cfg_file = Path(config_path) if config_path is not None else REPO_ROOT / "config.yaml"
    with cfg_file.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    val_cutoff = str(config["cutoffs"]["validation"][0])
    log_columns = list(config["supervised"]["log_transform_columns"])

    transactions, _, _, proc_manifest = read_processed(proc_path)
    ref_df = build_customer_features(transactions, val_cutoff)

    X_seg, _, seg_scaler = prepare_segmentation_matrix(ref_df)
    km_model = _fit_kmeans(X_seg, k=2, seed=42)

    scaler_path = out_models / "segmentation_scaler.joblib"
    kmeans_path = out_models / "segmentation_kmeans.joblib"
    joblib.dump(seg_scaler, scaler_path)
    joblib.dump(km_model, kmeans_path)

    full_feature_columns = list(FEATURE_COLUMNS)
    prep = build_pipeline(
        model_name="logistic_unweighted",
        feature_columns=full_feature_columns,
        log_columns=log_columns,
        seed=0,
    )[:-1]
    X_anom = prep.fit_transform(ref_df[full_feature_columns])
    if_scores, if_model = fit_isolation_forest(X_anom, seed=42)
    if_pipeline = Pipeline([*prep.steps, ("isolation_forest", if_model)])

    if_path = out_models / "isolation_forest.joblib"
    joblib.dump(if_pipeline, if_path)

    anomaly_threshold = float(np.percentile(if_scores, 95))

    selection_path = _resolve_report_file(rep_path, "phase4_selection.json")
    if selection_path is None:
        raise FileNotFoundError(f"phase4_selection.json not found under {rep_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    segments_path = _resolve_report_file(rep_path, "segments.csv")
    kmeans_label_map = _infer_kmeans_mapping(km_model.labels_, ref_df, segments_path)

    final_model_path = out_models / "final_model.joblib"
    if not final_model_path.is_file():
        raise FileNotFoundError(f"final_model.joblib not found at {final_model_path}")

    artifact_files = (
        "final_model.joblib",
        "segmentation_scaler.joblib",
        "segmentation_kmeans.joblib",
        "isolation_forest.joblib",
    )
    artifacts_sha256 = {
        name: sha256_file(out_models / name) for name in artifact_files
    }
    exported_commit = _git_commit_hash()
    provenance_sources = {
        "final_model.joblib": _git_commit_hash("reports/tables/phase4_selection.json"),
        "segmentation_scaler.joblib": _git_commit_hash("src/unsupervised/clustering.py"),
        "segmentation_kmeans.joblib": _git_commit_hash("src/unsupervised/clustering.py"),
        "isolation_forest.joblib": _git_commit_hash("src/unsupervised/anomalies.py"),
    }
    artifact_provenance = {
        name: {
            "sha256": artifacts_sha256[name],
            "source_commit": provenance_sources[name],
            "exported_at_commit": exported_commit,
        }
        for name in artifact_files
    }

    rl_cfg = config.get("rl", {})
    api_manifest: dict[str, Any] = {
        "commit": exported_commit,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "processed_commit": proc_manifest.get("commit"),
        "reference_cutoff": val_cutoff,
        "reference_population_size": len(ref_df),
        "selected_model": str(selection["selected_candidate"]),
        "base_model": str(selection.get("base_model", "logistic_unweighted")),
        "classification_threshold": float(selection["threshold"]),
        "anomaly_threshold": anomaly_threshold,
        "anomaly_percentile": 95,
        "features": {
            "supervised": full_feature_columns,
            "segmentation": list(SEGMENTATION_FEATURES),
            "anomaly": full_feature_columns,
        },
        "kmeans_label_map": kmeans_label_map,
        "segment_names": dict(SEGMENT_NAMES),
        "reorder": {
            "product": "85099B",
            "s": 270,
            "S": 593,
            "policy": "sS_baseline",
            "lead_time_days": int(rl_cfg.get("lead_time_days", 2)),
        },
        "artifacts": artifacts_sha256,
        "artifact_provenance": artifact_provenance,
    }

    manifest_path = out_models / "api_manifest.json"
    manifest_path.write_text(
        json.dumps(api_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return api_manifest


def verify_phase5_exports(
    processed_dir: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
) -> tuple[bool, bool]:
    """Verify saved segmentation and Isolation Forest artifacts match Phase 5 tables."""
    models_path = Path(models_dir)
    rep_path = Path(reports_dir)
    manifest = json.loads((models_path / "api_manifest.json").read_text(encoding="utf-8"))

    transactions, _, _, _ = read_processed(processed_dir)
    ref_df = build_customer_features(transactions, manifest["reference_cutoff"])

    seg_scaler = joblib.load(models_path / "segmentation_scaler.joblib")
    seg_kmeans = joblib.load(models_path / "segmentation_kmeans.joblib")
    seg_raw = np.log1p(ref_df[SEGMENTATION_FEATURES].to_numpy(dtype=float))
    seg_scaled = seg_scaler.transform(seg_raw)
    raw_preds = seg_kmeans.predict(seg_scaled)
    label_map = {int(k): int(v) for k, v in manifest["kmeans_label_map"].items()}
    mapped_preds = np.array([label_map[int(lbl)] for lbl in raw_preds], dtype=int)

    segments_path = _resolve_report_file(rep_path, "segments.csv")
    stored_seg = pd.read_csv(segments_path).set_index("CustomerID").reindex(ref_df.index)
    ari = float(adjusted_rand_score(stored_seg["cluster"].to_numpy(dtype=int), mapped_preds))
    seg_match = bool(
        ari == 1.0 and np.array_equal(stored_seg["cluster"].to_numpy(dtype=int), mapped_preds)
    )

    if_pipe = joblib.load(models_path / "isolation_forest.joblib")
    anom_cols = manifest["features"]["anomaly"]
    scores = -if_pipe.score_samples(ref_df[anom_cols])
    top50_idx = np.argsort(-scores, kind="mergesort")[:50]
    exported_top50_ids = set(ref_df.index.to_numpy(dtype=float)[top50_idx].tolist())

    anom_path = _resolve_report_file(rep_path, "anomaly_top50.csv")
    stored_anom = pd.read_csv(anom_path)
    stored_top50_ids = set(
        stored_anom.loc[stored_anom["is_top50_iforest"], "CustomerID"]
        .astype(float)
        .tolist()
    )
    anom_match = exported_top50_ids == stored_top50_ids
    return seg_match, anom_match
