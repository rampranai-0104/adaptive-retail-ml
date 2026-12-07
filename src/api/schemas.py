"""Pydantic v2 request and response schemas for the serving API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

NonNegFinite = Annotated[StrictInt | StrictFloat, Field(ge=0.0, allow_inf_nan=False)]


class PredictRequest(BaseModel):
    """Input features for 30-day repurchase probability prediction."""

    model_config = ConfigDict(extra="forbid")

    recency_days: NonNegFinite
    frequency: NonNegFinite
    monetary: NonNegFinite
    avg_order_value: NonNegFinite
    avg_items_per_order: NonNegFinite
    distinct_products: NonNegFinite
    tenure_days: NonNegFinite
    avg_days_between_purchases: NonNegFinite | None = None
    return_count: NonNegFinite
    return_share: NonNegFinite


class SegmentRequest(BaseModel):
    """Input features for customer segmentation."""

    model_config = ConfigDict(extra="forbid")

    recency_days: NonNegFinite
    frequency: NonNegFinite
    monetary: NonNegFinite
    avg_order_value: NonNegFinite
    distinct_products: NonNegFinite


class AnomalyRequest(BaseModel):
    """Input features for Isolation Forest behavioral anomaly scoring."""

    model_config = ConfigDict(extra="forbid")

    recency_days: NonNegFinite
    frequency: NonNegFinite
    monetary: NonNegFinite
    avg_order_value: NonNegFinite
    avg_items_per_order: NonNegFinite
    distinct_products: NonNegFinite
    tenure_days: NonNegFinite
    avg_days_between_purchases: NonNegFinite | None = None
    return_count: NonNegFinite
    return_share: NonNegFinite


class ReorderRequest(BaseModel):
    """On-hand stock. The rule assumes zero in-transit stock; do not send outstanding orders here."""

    model_config = ConfigDict(extra="forbid")

    on_hand_stock: NonNegFinite


class HealthResponse(BaseModel):
    """Service health and artifact provenance response."""

    model_config = ConfigDict(extra="forbid")

    status: str
    model_name: str
    artifacts: dict[str, str]
    model_source_commit: str
    service_commit: str


class PredictResponse(BaseModel):
    """Repurchase prediction response."""

    probability: float
    label: bool
    threshold: float
    model_name: str


class SegmentResponse(BaseModel):
    """Customer segment assignment response."""

    cluster_id: int
    cluster_name: str


class AnomalyResponse(BaseModel):
    """Behavioral anomaly score response (unusual behavior only, never fraud)."""

    score: float
    is_anomaly: bool
    threshold: float
    label: str


class ReorderResponse(BaseModel):
    """Baseline (s, S) reorder recommendation response."""

    order_quantity: int
    policy: str
    s: int
    S: int
    product: str
    evidence: str
    note: str
