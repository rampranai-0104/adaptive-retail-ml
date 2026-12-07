"""Streamlit dashboard calling the live serving API and reading stored reports only."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")

# Never label anomaly flags as "fraud" wording (forbidden).
MODEL_CARD_README_CONSTANTS = (
    "### Test result for selected candidate",
    "### Phase 4 limitations",
    "Test metrics were computed once, after the selection was locked. Validation numbers were used for tuning and are optimistic.",
)

_DEFAULT_LOOKUP_VALUES: dict[str, float | str] = {
    "recency_days": 30.0,
    "frequency": 3.0,
    "monetary": 450.0,
    "avg_order_value": 150.0,
    "avg_items_per_order": 80.0,
    "distinct_products": 20.0,
    "tenure_days": 120.0,
    "avg_days_between_purchases": "40.0",
    "return_count": 0.0,
    "return_share": 0.0,
}


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from start until requirements.txt is found."""
    current = (start or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        if (directory / "requirements.txt").is_file():
            return directory
    raise FileNotFoundError("Could not locate repository root containing requirements.txt")


def call_api(
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> tuple[int | None, Any]:
    """Call API_URL + path with 60s timeout, returning (status_code, body) without raising."""
    normalized_path = path if path.startswith("/") else f"/{path}"
    url = f"{API_URL}{normalized_path}"
    try:
        with httpx.Client(timeout=60.0, transport=transport) as client:
            if payload is None:
                response = client.get(url)
            else:
                response = client.post(url, json=payload)
        try:
            body: Any = response.json()
        except ValueError:
            body = {"detail": response.text}
        return response.status_code, body
    except httpx.HTTPError as exc:
        return None, str(exc)


def _extract_readme_model_card_block(readme_text: str) -> str:
    start_marker = MODEL_CARD_README_CONSTANTS[0]
    end_marker = MODEL_CARD_README_CONSTANTS[1]
    start_idx = readme_text.find(start_marker)
    if start_idx == -1:
        return ""
    end_idx = readme_text.find(end_marker, start_idx)
    if end_idx == -1:
        return readme_text[start_idx:].strip()
    return readme_text[start_idx:end_idx].strip()


def _load_static_bundle(repo_root: Path) -> dict[str, Any]:
    manifest = json.loads(
        (repo_root / "models" / "api_manifest.json").read_text(encoding="utf-8")
    )
    segment_profiles = pd.read_csv(
        repo_root / "reports" / "tables" / "segment_profiles.csv"
    )
    segment_assignments = pd.read_csv(
        repo_root / "reports" / "tables" / "segments.csv",
        usecols=["cluster"],
    )
    cluster_counts = (
        segment_assignments["cluster"]
        .value_counts()
        .sort_index()
        .rename("customer_count")
        .reset_index()
    )
    anomaly_top50 = pd.read_csv(
        repo_root / "reports" / "tables" / "anomaly_top50.csv"
    ).head(50)
    phase4_candidates = pd.read_csv(
        repo_root / "reports" / "tables" / "phase4_candidates.csv"
    )
    phase4_selection = json.loads(
        (repo_root / "reports" / "tables" / "phase4_selection.json").read_text(
            encoding="utf-8"
        )
    )
    readme_block = _extract_readme_model_card_block(
        (repo_root / "README.md").read_text(encoding="utf-8")
    )
    return {
        "manifest": manifest,
        "segment_profiles": segment_profiles,
        "cluster_counts": cluster_counts,
        "segment_sizes_image": repo_root / "reports" / "figures" / "segment_sizes.png",
        "anomaly_top50": anomaly_top50,
        "phase4_candidates": phase4_candidates,
        "phase4_selection": phase4_selection,
        "readme_block": readme_block,
    }


def _render_api_response(label: str, status: int | None, body: Any) -> None:
    if status == 200:
        st.success(f"{label}: HTTP 200")
        return
    if status is None:
        st.error(f"{label}: connection or timeout error")
        st.code(str(body))
        return
    st.error(f"{label}: HTTP {status}")
    st.json(body) if isinstance(body, (dict, list)) else st.code(str(body))


def _render_customer_lookup_tab(manifest: dict[str, Any]) -> None:
    st.subheader("Customer lookup")
    supervised_cols = list(manifest["features"]["supervised"])
    seg_cols = list(manifest["features"]["segmentation"])

    with st.form("customer_lookup_form"):
        col_left, col_right = st.columns(2)
        inputs: dict[str, Any] = {}
        blank_avg_days_error: str | None = None

        for idx, feat in enumerate(supervised_cols):
            target_col = col_left if idx % 2 == 0 else col_right
            with target_col:
                if feat == "avg_days_between_purchases":
                    raw_val = st.text_input(
                        "avg_days_between_purchases (blank sends null)",
                        value=str(_DEFAULT_LOOKUP_VALUES[feat]),
                    ).strip()
                    if raw_val == "":
                        inputs[feat] = None
                    else:
                        try:
                            parsed = float(raw_val)
                            if not math.isfinite(parsed) or parsed < 0.0:
                                blank_avg_days_error = (
                                    "avg_days_between_purchases must be non-negative and finite."
                                )
                            inputs[feat] = parsed
                        except ValueError:
                            blank_avg_days_error = (
                                "avg_days_between_purchases must be numeric or blank."
                            )
                            inputs[feat] = None
                else:
                    inputs[feat] = st.number_input(
                        feat,
                        min_value=0.0,
                        value=float(_DEFAULT_LOOKUP_VALUES[feat]),
                    )

        submitted = st.form_submit_button("Score customer")

    if submitted:
        if blank_avg_days_error is not None:
            st.error(blank_avg_days_error)
            return

        seg_payload = {col: inputs[col] for col in seg_cols}
        rep_status, rep_body = call_api("/predict-repurchase", inputs)
        seg_status, seg_body = call_api("/segment", seg_payload)
        anom_status, anom_body = call_api("/anomaly-score", inputs)

        if rep_status == 200:
            st.metric(
                "Repurchase probability",
                f"{rep_body['probability']:.4f}",
                help=f"Threshold: {rep_body['threshold']}",
            )
            st.write(
                f"Prediction label (threshold {rep_body['threshold']}): "
                f"**{rep_body['label']}** (`{rep_body['model_name']}`)"
            )
        else:
            _render_api_response("/predict-repurchase", rep_status, rep_body)

        if seg_status == 200:
            st.write(
                f"Segment: **{seg_body['cluster_name']}** "
                f"(cluster {seg_body['cluster_id']})"
            )
        else:
            _render_api_response("/segment", seg_status, seg_body)

        if anom_status == 200:
            st.write(
                f"Anomaly score (unusual behavior): **{anom_body['score']:.4f}** | "
                f"Flagged as unusual behavior: **{anom_body['is_anomaly']}** "
                f"(threshold {anom_body['threshold']:.4f})"
            )
        else:
            _render_api_response("/anomaly-score", anom_status, anom_body)


def _render_segments_tab(bundle: dict[str, Any]) -> None:
    st.subheader("Customer segments")
    profiles = bundle["segment_profiles"].copy()
    counts = bundle["cluster_counts"]
    merged = profiles.merge(counts, on="cluster", how="left")
    segment_names = bundle["manifest"].get("segment_names", {})
    merged.insert(
        1,
        "segment_name",
        [segment_names.get(str(int(c)), str(c)) for c in merged["cluster"]],
    )
    st.dataframe(merged, width="stretch")
    st.image(str(bundle["segment_sizes_image"]), caption="Segment sizes")
    st.caption(
        "Segmentation at reference cutoff 2011-08-09, k=2, selected by the "
        "pre-registered rule. Silhouette for k=3 to 7 is about 0.22 to 0.25; "
        "the two-segment split is the strongest single division, not proof of "
        "two customer types."
    )


def _render_unusual_behaviour_tab(bundle: dict[str, Any]) -> None:
    st.subheader("Unusual behaviour (top 50)")
    st.dataframe(bundle["anomaly_top50"], width="stretch")
    st.caption(
        "Customers ranked by Isolation Forest and LOF. Flags are unusual behaviour "
        "relative to the reference population only. The flag rate is set by the "
        "95th-percentile threshold, not by the data. The two methods agree on 25 of 50."
    )


def _render_reorder_tab(manifest: dict[str, Any]) -> None:
    st.subheader("Reorder check")
    reorder_cfg = manifest["reorder"]
    st.info(
        f"Manifest policy `{reorder_cfg['policy']}` for product `{reorder_cfg['product']}`: "
        f"s = {reorder_cfg['s']}, S = {reorder_cfg['S']}, "
        f"lead time = {reorder_cfg['lead_time_days']} days"
    )
    st.warning(
        "Enter on-hand stock only. Do not include stock with outstanding orders; "
        "the rule assumes zero in-transit stock and a 2-day lead time."
    )
    on_hand_stock = st.number_input("on_hand_stock", min_value=0, value=100, step=1)
    if st.button("Get reorder recommendation"):
        status, body = call_api(
            "/reorder-recommendation", {"on_hand_stock": int(on_hand_stock)}
        )
        if status == 200:
            st.metric("Recommended order_quantity", body["order_quantity"])
            st.write(f"Policy: `{body['policy']}` | s={body['s']}, S={body['S']} | Product: `{body['product']}`")
            st.write("API note:")
            st.code(body["note"])
        else:
            _render_api_response("/reorder-recommendation", status, body)


def _render_model_card_tab(bundle: dict[str, Any]) -> None:
    st.subheader("Model card")
    selection = bundle["phase4_selection"]
    st.write(
        f"Selected candidate: **`{selection['selected_candidate']}`** "
        f"(base model: `{selection['base_model']}`, threshold: `{selection['threshold']}`)"
    )
    st.write("Validation metrics (selected candidate):")
    st.json(selection["validation_metrics"])

    st.write("Phase 4 validation candidate comparison:")
    st.dataframe(bundle["phase4_candidates"], width="stretch")

    st.write("Phase 4 held-out metrics (from README):")
    if bundle["readme_block"]:
        st.markdown(bundle["readme_block"])
    st.info(MODEL_CARD_README_CONSTANTS[2])

    st.subheader("Phase 6 inventory RL summary")
    st.write(
        "The learned policies (Q-learning and SARSA) did not beat the (s, S) rule "
        "under any evaluated setting. The random policy was the best policy on validation."
    )


def render_app() -> None:
    """Render the five-tab Streamlit dashboard."""
    st.set_page_config(page_title="Adaptive Retail ML Dashboard", layout="wide")
    st.title("Adaptive Retail ML Dashboard")
    st.caption(f"Live API endpoint: {API_URL}")

    repo_root = find_repo_root()
    bundle = _load_static_bundle(repo_root)

    tabs = st.tabs(
        [
            "Customer lookup",
            "Segments",
            "Unusual behaviour",
            "Reorder check",
            "Model card",
        ]
    )
    with tabs[0]:
        _render_customer_lookup_tab(bundle["manifest"])
    with tabs[1]:
        _render_segments_tab(bundle)
    with tabs[2]:
        _render_unusual_behaviour_tab(bundle)
    with tabs[3]:
        _render_reorder_tab(bundle["manifest"])
    with tabs[4]:
        _render_model_card_tab(bundle)


if __name__ == "__main__":
    render_app()
