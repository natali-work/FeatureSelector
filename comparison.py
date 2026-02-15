"""
Comparison module: evaluate feature subsets produced by each selection method.

For every method, the top-k features are scored on two axes:
  * Silhouette Score  – how well the groups cluster in the feature subspace
  * Cross-Validated Accuracy – classification performance (linear SVM, 5-fold)

A consensus analysis identifies features that are consistently ranked highly
across multiple methods.
"""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from config import CV_FOLDS, RANDOM_SEED, TOP_K_VALUES


def _evaluate_subset(X: pd.DataFrame, y: pd.Series, features: list[str]):
    """
    Compute silhouette score and 5-fold CV accuracy for a feature subset.

    Returns (silhouette, cv_mean, cv_std).
    """
    Xsub = X[features].values

    # Silhouette (needs >=2 labels and >=2 samples per label)
    try:
        sil = silhouette_score(Xsub, y)
    except ValueError:
        sil = np.nan

    # Cross-validated SVM accuracy
    svc = SVC(kernel="linear", random_state=RANDOM_SEED)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_SEED)
    scores = cross_val_score(svc, Xsub, y, cv=cv, scoring="accuracy")
    return sil, scores.mean(), scores.std()


def compare_methods(X_scaled: pd.DataFrame, y: pd.Series,
                    all_results: dict,
                    top_k_values: list[int] = TOP_K_VALUES):
    """
    Build a summary table evaluating every feature-selection method at
    each requested *top_k*.

    Parameters
    ----------
    X_scaled : pd.DataFrame
        Standardised feature matrix.
    y : pd.Series
        Group labels.
    all_results : dict
        Combined dict from ``run_all_unsupervised`` and
        ``run_all_supervised`` – keys are method names, values contain
        ``"selected"`` (ordered list of features, best first).
    top_k_values : list[int]
        Numbers of top features to evaluate.

    Returns
    -------
    summary : pd.DataFrame
        Columns: ``method``, ``top_k``, ``silhouette``, ``cv_accuracy_mean``,
        ``cv_accuracy_std``, ``category`` (supervised / unsupervised).
    """
    unsupervised_names = {"Variance Threshold", "PCA Loadings",
                          "Correlation Filtering"}
    rows = []

    for method_name, result in all_results.items():
        selected = result["selected"]
        category = ("unsupervised" if method_name in unsupervised_names
                    else "supervised")

        for k in top_k_values:
            top_features = selected[:k]
            # Keep only features that actually exist in X_scaled
            top_features = [f for f in top_features if f in X_scaled.columns]
            if len(top_features) < 2:
                continue

            sil, cv_mean, cv_std = _evaluate_subset(
                X_scaled, y, top_features
            )
            rows.append({
                "method": method_name,
                "category": category,
                "top_k": k,
                "n_features_used": len(top_features),
                "silhouette": round(sil, 4),
                "cv_accuracy_mean": round(cv_mean, 4),
                "cv_accuracy_std": round(cv_std, 4),
            })

    summary = pd.DataFrame(rows)
    return summary


def consensus_features(all_results: dict, top_k: int = 50,
                       min_methods: int = 3):
    """
    Find features that appear in the top-k of at least *min_methods* methods.

    Returns
    -------
    consensus_df : pd.DataFrame
        ``["feature", "n_methods", "methods"]`` sorted descending.
    """
    counter: Counter = Counter()
    method_tracker: dict[str, list[str]] = {}

    for method_name, result in all_results.items():
        top = result["selected"][:top_k]
        for feat in top:
            counter[feat] += 1
            method_tracker.setdefault(feat, []).append(method_name)

    rows = [
        {
            "feature": feat,
            "n_methods": count,
            "methods": ", ".join(method_tracker[feat]),
        }
        for feat, count in counter.items()
        if count >= min_methods
    ]
    consensus_df = (
        pd.DataFrame(rows)
        .sort_values("n_methods", ascending=False)
        .reset_index(drop=True)
    )
    return consensus_df
