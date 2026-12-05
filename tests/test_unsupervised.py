"""Unit tests for Phase 5 clustering, PCA, and anomaly detection."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from src.unsupervised.anomalies import (
    fit_isolation_forest,
    prepare_anomaly_matrix,
    top_k_overlap,
)
from src.unsupervised.clustering import (
    SEGMENTATION_FEATURES,
    choose_k,
    cluster_summary,
    prepare_segmentation_matrix,
    run_dbscan,
    run_kmeans,
)
from src.unsupervised.pca import components_for_variance, fit_pca, project_2d


class _NoTestSplitDict(dict):
    """Dict subclass that raises KeyError if 'test' is accessed."""

    def __getitem__(self, key: object) -> object:
        if key == "test":
            raise KeyError("Forbidden split key 'test' accessed.")
        return super().__getitem__(key)

    def get(self, key: object, default: object = None) -> object:
        if key == "test":
            raise KeyError("Forbidden split key 'test' accessed.")
        return super().get(key, default)


def test_kmeans_recovers_separated_blobs() -> None:
    X, y_true = make_blobs(
        n_samples=180,
        centers=[(-8.0, -8.0), (0.0, 8.0), (8.0, -2.0)],
        cluster_std=0.6,
        random_state=42,
    )
    labels = run_kmeans(X, k=3, seed=42)
    assert adjusted_rand_score(y_true, labels) >= 0.95


def test_choose_k_respects_size_floor() -> None:
    # Two main well-separated clusters (49 pts each) plus 2 tight points nearby c2.
    # At k=3, those 2 points form a 2% cluster (below min_share=0.05) with highest silhouette.
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=(0.0, 0.0), scale=0.1, size=(49, 2))
    c2 = rng.normal(loc=(10.0, 0.0), scale=0.1, size=(49, 2))
    tiny = np.array([[15.0, 0.0], [15.01, 0.0]])
    X = np.vstack([c1, c2, tiny])

    result = choose_k(X, k_range=[2, 3], min_share=0.05, seed=42)
    assert result["best_unconstrained_k"] == 3
    assert result["best_unconstrained_violated_floor"] is True
    assert result["chosen_k"] == 2


def test_dbscan_noise_share_reported() -> None:
    rng = np.random.default_rng(7)
    core = rng.normal(loc=0.0, scale=0.2, size=(90, 2))
    outliers = np.array([[10.0 + i * 3.0, 10.0 + i * 3.0] for i in range(10)])
    X = np.vstack([core, outliers])

    res = run_dbscan(X, eps=0.8, min_samples=5)
    assert res["noise_share"] == pytest.approx(0.10, abs=1e-9)
    assert res["n_clusters"] == 1


def test_pca_components_for_variance() -> None:
    rng = np.random.default_rng(42)
    n = 300
    # Construct orthogonal features with variances 90, 8, 1.5, 0.5 (total=100).
    # First 1 component = 90% (>= 80%). Or variances 60, 25, 10, 5 -> 2 components = 85%.
    x1 = rng.normal(0.0, np.sqrt(60.0), size=n)
    x2 = rng.normal(0.0, np.sqrt(25.0), size=n)
    x3 = rng.normal(0.0, np.sqrt(10.0), size=n)
    x4 = rng.normal(0.0, np.sqrt(5.0), size=n)
    X = np.column_stack([x1, x2, x3, x4])
    X = X - X.mean(axis=0)

    pca, summary = fit_pca(X)
    assert components_for_variance(summary, 0.80) == 2
    proj = project_2d(pca, X)
    assert proj.shape == (n, 2)


def test_isolation_forest_flags_outlier() -> None:
    rng = np.random.default_rng(42)
    inliers = rng.normal(0.0, 0.5, size=(120, 4))
    extreme = np.array([[25.0, 25.0, 25.0, 25.0]])
    X = np.vstack([inliers, extreme])

    scores, _ = fit_isolation_forest(X, seed=42)
    assert int(np.argmax(scores)) == 120


def test_top_k_overlap() -> None:
    scores_a = [10.0, 9.0, 8.0, 1.0, 2.0]  # top 3 indices: {0, 1, 2}
    scores_b = [1.0, 9.0, 8.0, 10.0, 2.0]  # top 3 indices: {3, 1, 2}
    res = top_k_overlap(scores_a, scores_b, k=3)
    assert res["overlap_indices"] == [1, 2]
    assert res["overlap_count"] == 2
    assert res["overlap_share"] == pytest.approx(2.0 / 3.0)


def test_reference_population_excludes_test() -> None:
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame(
        {
            "CustomerID": np.arange(1, n + 1, dtype=float),
            "cutoff": pd.Timestamp("2011-08-09"),
            "recency_days": rng.uniform(1.0, 60.0, size=n),
            "frequency": rng.integers(1, 10, size=n).astype(float),
            "monetary": rng.uniform(20.0, 500.0, size=n),
            "avg_order_value": rng.uniform(10.0, 100.0, size=n),
            "avg_items_per_order": rng.uniform(1.0, 8.0, size=n),
            "distinct_products": rng.integers(1, 20, size=n).astype(float),
            "tenure_days": rng.uniform(10.0, 120.0, size=n),
            "avg_days_between_purchases": np.where(
                np.arange(n) % 3 == 0, np.nan, rng.uniform(1.0, 20.0, size=n)
            ),
            "return_count": rng.integers(0, 3, size=n).astype(float),
            "return_share": rng.uniform(0.0, 0.2, size=n),
        }
    )
    splits = _NoTestSplitDict({"train": df, "validation": df})
    ref_df = splits["validation"].set_index("CustomerID")

    X_seg, ids, _ = prepare_segmentation_matrix(ref_df)
    labels = run_kmeans(X_seg, k=3, seed=42)
    summary = cluster_summary(ref_df[SEGMENTATION_FEATURES], labels)
    assert len(ids) == n
    assert summary["size"].sum() == n

    feature_cols = [c for c in ref_df.columns if c != "cutoff"]
    X_anom = prepare_anomaly_matrix(
        ref_df,
        feature_columns=feature_cols,
        log_columns=["monetary", "frequency", "distinct_products", "return_count"],
    )
    assert X_anom.shape[0] == n

    with pytest.raises(KeyError):
        _ = splits["test"]
