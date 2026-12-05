"""PCA and explained variance."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def fit_pca(X: np.ndarray) -> tuple[PCA, pd.DataFrame]:
    """Fit PCA on scaled segmentation features and return a variance summary table."""
    pca = PCA()
    pca.fit(X)
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    summary = pd.DataFrame(
        {
            "component": np.arange(1, len(ratios) + 1, dtype=int),
            "explained_variance_ratio": ratios.astype(float),
            "cumulative_variance_ratio": cumulative.astype(float),
        }
    )
    return pca, summary


def project_2d(pca: PCA, X: np.ndarray) -> np.ndarray:
    """Project observations onto the first two principal components."""
    return pca.transform(X)[:, :2]


def components_for_variance(summary: pd.DataFrame, threshold: float) -> int:
    """Return the smallest component count reaching the cumulative variance threshold."""
    matching = summary.loc[summary["cumulative_variance_ratio"] >= threshold, "component"]
    if matching.empty:
        return int(summary["component"].max())
    return int(matching.iloc[0])
