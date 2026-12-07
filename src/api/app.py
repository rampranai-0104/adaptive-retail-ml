"""FastAPI application serving Phase 4, 5, and 6 frozen artifacts."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request

from src.rl.baselines import sS_policy
from src.unsupervised.clustering import transform_segmentation_matrix

from .artifacts import load_artifacts
from .schemas import (
    AnomalyRequest,
    AnomalyResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReorderRequest,
    ReorderResponse,
    SegmentRequest,
    SegmentResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def create_app(models_dir: str | Path = DEFAULT_MODELS_DIR) -> FastAPI:
    """Create the FastAPI app with startup SHA-256 artifact verification."""
    resolved_models_dir = Path(models_dir)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.bundle = load_artifacts(resolved_models_dir)
        yield

    application = FastAPI(
        title="Adaptive Retail Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )

    def _bundle(request: Request) -> dict[str, Any]:
        return request.app.state.bundle

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        bundle = _bundle(request)
        manifest = bundle["manifest"]
        return HealthResponse(
            status="ok",
            model_name=str(manifest["selected_model"]),
            artifacts=dict(manifest["artifacts"]),
            model_source_commit=str(manifest["commit"]),
            service_commit=os.environ.get("SERVICE_COMMIT", "unknown"),
        )

    @application.post("/predict-repurchase", response_model=PredictResponse)
    def predict_repurchase(
        payload: PredictRequest, request: Request
    ) -> PredictResponse:
        bundle = _bundle(request)
        manifest = bundle["manifest"]
        feature_cols = manifest["features"]["supervised"]
        row = payload.model_dump()
        if row["avg_days_between_purchases"] is None:
            row["avg_days_between_purchases"] = np.nan
        df = pd.DataFrame([row], columns=feature_cols)
        prob = float(bundle["final_model"].predict_proba(df)[:, 1][0])
        threshold = float(manifest["classification_threshold"])
        return PredictResponse(
            probability=prob,
            label=bool(prob >= threshold),
            threshold=threshold,
            model_name=str(manifest["selected_model"]),
        )

    @application.post("/segment", response_model=SegmentResponse)
    def segment(payload: SegmentRequest, request: Request) -> SegmentResponse:
        bundle = _bundle(request)
        manifest = bundle["manifest"]
        seg_cols = manifest["features"]["segmentation"]
        df = pd.DataFrame([payload.model_dump()], columns=seg_cols)
        scaled = transform_segmentation_matrix(df, bundle["segmentation_scaler"])
        raw_cluster = int(bundle["segmentation_kmeans"].predict(scaled)[0])
        label_map = {int(k): int(v) for k, v in manifest["kmeans_label_map"].items()}
        cluster_id = label_map[raw_cluster]
        cluster_name = str(manifest["segment_names"][str(cluster_id)])
        return SegmentResponse(cluster_id=cluster_id, cluster_name=cluster_name)

    @application.post("/anomaly-score", response_model=AnomalyResponse)
    def anomaly_score(payload: AnomalyRequest, request: Request) -> AnomalyResponse:
        bundle = _bundle(request)
        manifest = bundle["manifest"]
        anom_cols = manifest["features"]["anomaly"]
        row = payload.model_dump()
        if row["avg_days_between_purchases"] is None:
            row["avg_days_between_purchases"] = np.nan
        df = pd.DataFrame([row], columns=anom_cols)
        score = float(-bundle["isolation_forest"].score_samples(df)[0])
        threshold = float(manifest["anomaly_threshold"])
        return AnomalyResponse(
            score=score,
            is_anomaly=bool(score > threshold),
            threshold=threshold,
            label="unusual behavior",
        )

    @application.post("/reorder-recommendation", response_model=ReorderResponse)
    def reorder_recommendation(
        payload: ReorderRequest, request: Request
    ) -> ReorderResponse:
        bundle = _bundle(request)
        reorder_cfg = bundle["manifest"]["reorder"]
        s_val = int(reorder_cfg["s"])
        S_val = int(reorder_cfg["S"])
        lead_time = int(reorder_cfg.get("lead_time_days", 2))
        policy_fn = sS_policy(s_val, S_val)
        env_stub = SimpleNamespace(stock=float(payload.on_hand_stock), pipeline=[])
        order_qty = int(policy_fn(env_stub))
        return ReorderResponse(
            order_quantity=order_qty,
            policy=str(reorder_cfg["policy"]),
            s=s_val,
            S=S_val,
            product=str(reorder_cfg["product"]),
            evidence="weak",
            note=(
                f"Simple rule chosen for transparency (assumes {lead_time}-day lead time and "
                "zero in-transit pipeline stock); it was not the best-performing policy in "
                "Phase 6 validation."
            ),
        )

    return application


app = create_app()
