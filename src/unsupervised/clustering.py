"""Segmentation: K-Means, Agglomerative, DBSCAN, GMM."""

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEGMENTATION_FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "distinct_products",
]


def prepare_segmentation_matrix(
    customer_features: pd.DataFrame,
) -> tuple[np.ndarray, pd.Index, StandardScaler]:
    """Apply log1p to segmentation features and standardize on the reference population."""
    if "CustomerID" in customer_features.columns:
        customer_ids = pd.Index(customer_features["CustomerID"], name="CustomerID")
    else:
        customer_ids = customer_features.index.copy()
        customer_ids.name = "CustomerID"

    raw = customer_features[SEGMENTATION_FEATURES].to_numpy(dtype=float)
    logged = np.log1p(raw)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(logged)
    return matrix, customer_ids, scaler


def transform_segmentation_matrix(
    customer_features: pd.DataFrame,
    scaler: StandardScaler,
) -> np.ndarray:
    """Apply log1p and an already-fitted segmentation scaler without refitting."""
    raw = customer_features[SEGMENTATION_FEATURES].to_numpy(dtype=float)
    logged = np.log1p(raw)
    return scaler.transform(logged)


def _fit_kmeans(X: np.ndarray, k: int, seed: int) -> KMeans:
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    model.fit(X)
    return model


def run_kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fit K-Means and return cluster assignments."""
    return _fit_kmeans(X, k, seed).labels_


def run_agglomerative(X: np.ndarray, k: int) -> np.ndarray:
    """Fit Ward-linkage Agglomerative clustering and return cluster assignments."""
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    return model.fit_predict(X)


def run_dbscan(X: np.ndarray, eps: float, min_samples: int) -> dict[str, Any]:
    """Fit DBSCAN and report labels, noise share, cluster count, and non-noise silhouette."""
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    noise_mask = labels == -1
    noise_share = float(np.mean(noise_mask))
    non_noise_labels = labels[~noise_mask]
    unique_clusters = np.unique(non_noise_labels)
    n_clusters = len(unique_clusters)

    sil_non_noise: float | None = None
    if n_clusters >= 2 and len(non_noise_labels) > n_clusters:
        sil_non_noise = float(silhouette_score(X[~noise_mask], non_noise_labels))

    return {
        "labels": labels,
        "noise_share": noise_share,
        "n_clusters": n_clusters,
        "silhouette_non_noise": sil_non_noise,
    }


def run_gmm(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fit full-covariance Gaussian Mixture Model and return cluster assignments."""
    model = GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=seed,
    )
    return model.fit_predict(X)


def cluster_summary(
    customer_features: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Compute per-cluster size, size share, and median of each raw feature."""
    feature_cols = [
        col for col in customer_features.columns if col != "CustomerID"
    ]
    df = customer_features[feature_cols].copy()
    df["cluster"] = np.asarray(labels)
    total = float(len(df))

    grouped = df.groupby("cluster", sort=True)
    sizes = grouped.size()
    medians = grouped[feature_cols].median()

    summary = medians.copy()
    summary.insert(0, "size_share", (sizes / total).to_numpy(dtype=float))
    summary.insert(0, "size", sizes.to_numpy(dtype=int))
    return summary.reset_index()


def choose_k(
    X: np.ndarray,
    k_range: Iterable[int],
    min_share: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate K-Means across k_range and choose k maximizing silhouette with a size floor."""
    rows = []
    n_samples = len(X)
    for k in k_range:
        model = _fit_kmeans(X, int(k), seed)
        labels = model.labels_
        counts = np.bincount(labels, minlength=int(k))
        smallest_share = float(counts.min() / float(n_samples))
        rows.append(
            {
                "k": int(k),
                "silhouette": float(silhouette_score(X, labels)),
                "davies_bouldin": float(davies_bouldin_score(X, labels)),
                "inertia": float(model.inertia_),
                "smallest_cluster_share": smallest_share,
                "meets_min_share": bool(smallest_share >= min_share),
            }
        )

    table = pd.DataFrame(rows)
    best_unconstrained_idx = int(table["silhouette"].idxmax())
    best_unconstrained_k = int(table.loc[best_unconstrained_idx, "k"])

    eligible = table.loc[table["meets_min_share"]]
    if eligible.empty:
        raise ValueError(
            f"No k in {list(table['k'])} satisfies min_share={min_share}."
        )

    best_eligible_idx = int(eligible["silhouette"].idxmax())
    chosen_k = int(eligible.loc[best_eligible_idx, "k"])

    return {
        "table": table,
        "chosen_k": chosen_k,
        "best_unconstrained_k": best_unconstrained_k,
        "best_unconstrained_violated_floor": chosen_k != best_unconstrained_k,
    }
