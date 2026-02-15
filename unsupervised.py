"""
Unsupervised feature selection methods.

These methods rank or filter features *without* using group labels,
relying only on the statistical properties of the feature matrix.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import (
    CORRELATION_THRESHOLD,
    PCA_VARIANCE_EXPLAINED,
    VARIANCE_PERCENTILE,
)


# ======================================================================
# 1. Variance Threshold
# ======================================================================
def variance_threshold(X: pd.DataFrame, percentile: int = VARIANCE_PERCENTILE):
    """
    Remove features whose variance (after z-scoring) falls below the given
    percentile, then return the remaining features ranked by variance.

    Parameters
    ----------
    X : pd.DataFrame
        Scaled feature matrix.
    percentile : int
        Features below this percentile of variance are dropped.

    Returns
    -------
    ranked : pd.DataFrame
        DataFrame with columns ``["feature", "variance"]`` sorted descending.
    selected : list[str]
        Feature names that survived the threshold.
    """
    variances = X.var()
    cutoff = np.percentile(variances, percentile)
    mask = variances >= cutoff
    selected = variances[mask].sort_values(ascending=False)
    ranked = pd.DataFrame({
        "feature": selected.index,
        "variance": selected.values,
    }).reset_index(drop=True)
    return ranked, ranked["feature"].tolist()


# ======================================================================
# 2. PCA Top Loadings
# ======================================================================
def pca_top_loadings(X: pd.DataFrame,
                     variance_target: float = PCA_VARIANCE_EXPLAINED):
    """
    Fit PCA and identify the features with the highest absolute loadings
    across the components that cumulatively explain *variance_target* of the
    total variance.

    Parameters
    ----------
    X : pd.DataFrame
        Scaled feature matrix.
    variance_target : float
        Cumulative explained-variance ratio to reach (e.g. 0.95).

    Returns
    -------
    ranked : pd.DataFrame
        ``["feature", "loading_score"]`` sorted descending.
    selected : list[str]
        All features ordered by aggregated loading importance.
    n_components : int
        Number of PCA components used.
    """
    pca = PCA(random_state=42)
    pca.fit(X)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, variance_target) + 1)
    n_components = min(n_components, len(cumvar))

    # Aggregate absolute loadings across kept components, weighted by
    # the variance each component explains.
    weights = pca.explained_variance_ratio_[:n_components]
    loadings = np.abs(pca.components_[:n_components])  # (n_comp, n_features)
    weighted_loadings = (loadings * weights[:, np.newaxis]).sum(axis=0)

    feature_names = X.columns.tolist()
    ranked = (
        pd.DataFrame({"feature": feature_names, "loading_score": weighted_loadings})
        .sort_values("loading_score", ascending=False)
        .reset_index(drop=True)
    )
    return ranked, ranked["feature"].tolist(), n_components


# ======================================================================
# 3. Correlation Filtering
# ======================================================================
def correlation_filtering(X: pd.DataFrame,
                          threshold: float = CORRELATION_THRESHOLD):
    """
    Iteratively remove one feature from every pair whose Pearson |r| exceeds
    *threshold*. The feature with *lower* variance is removed.

    Parameters
    ----------
    X : pd.DataFrame
        Scaled feature matrix.
    threshold : float
        Absolute correlation above which one feature is dropped.

    Returns
    -------
    ranked : pd.DataFrame
        Remaining features ranked by variance.
    selected : list[str]
        Feature names that survived filtering.
    n_removed : int
        Number of features removed.
    """
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    )

    variances = X.var()
    to_drop = set()

    for col in upper.columns:
        highly_corr = upper.index[upper[col] > threshold].tolist()
        for other in highly_corr:
            if col in to_drop:
                break
            # Drop the feature with lower variance
            if variances[col] >= variances[other]:
                to_drop.add(other)
            else:
                to_drop.add(col)

    selected_cols = [c for c in X.columns if c not in to_drop]
    ranked = (
        pd.DataFrame({
            "feature": selected_cols,
            "variance": variances[selected_cols].values,
        })
        .sort_values("variance", ascending=False)
        .reset_index(drop=True)
    )
    return ranked, ranked["feature"].tolist(), len(to_drop)


# ======================================================================
# Convenience wrapper
# ======================================================================
def run_all_unsupervised(X_scaled: pd.DataFrame):
    """
    Run every unsupervised method and return a dict of results.

    Parameters
    ----------
    X_scaled : pd.DataFrame
        Feature matrix **already standardised** (zero-mean, unit-variance).

    Returns
    -------
    results : dict
        Keys are method names; values are dicts with ``"ranked"`` (DataFrame)
        and ``"selected"`` (list of feature names).
    """
    results = {}

    # Variance Threshold
    ranked, selected = variance_threshold(X_scaled)
    results["Variance Threshold"] = {"ranked": ranked, "selected": selected}
    print(f"    Variance Threshold: kept {len(selected)} features")

    # PCA Loadings
    ranked, selected, n_comp = pca_top_loadings(X_scaled)
    results["PCA Loadings"] = {"ranked": ranked, "selected": selected}
    print(f"    PCA Loadings: ranked {len(selected)} features "
          f"({n_comp} components for {PCA_VARIANCE_EXPLAINED*100:.0f}% var)")

    # Correlation Filtering
    ranked, selected, n_removed = correlation_filtering(X_scaled)
    results["Correlation Filtering"] = {"ranked": ranked, "selected": selected}
    print(f"    Correlation Filtering: kept {len(selected)} features "
          f"(removed {n_removed})")

    return results
