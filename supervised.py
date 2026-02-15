"""
Supervised feature selection methods.

These methods use the toxin-group labels to score and rank features
by their ability to discriminate between groups A, B, and C.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from config import RANDOM_SEED


# ======================================================================
# 1. ANOVA F-test
# ======================================================================
def anova_f_test(X: pd.DataFrame, y: pd.Series):
    """
    One-way ANOVA F-statistic for each feature against the group labels.

    Returns
    -------
    ranked : pd.DataFrame  ``["feature", "f_score", "p_value"]``
    """
    f_scores, p_values = f_classif(X, y)
    ranked = (
        pd.DataFrame({
            "feature": X.columns,
            "f_score": f_scores,
            "p_value": p_values,
        })
        .sort_values("f_score", ascending=False)
        .reset_index(drop=True)
    )
    return ranked, ranked["feature"].tolist()


# ======================================================================
# 2. Mutual Information
# ======================================================================
def mutual_information(X: pd.DataFrame, y: pd.Series):
    """
    Estimate mutual information between each feature and the group labels.

    Returns
    -------
    ranked : pd.DataFrame  ``["feature", "mi_score"]``
    """
    mi = mutual_info_classif(X, y, discrete_features=False,
                             random_state=RANDOM_SEED)
    ranked = (
        pd.DataFrame({"feature": X.columns, "mi_score": mi})
        .sort_values("mi_score", ascending=False)
        .reset_index(drop=True)
    )
    return ranked, ranked["feature"].tolist()


# ======================================================================
# 3. Random Forest Importance
# ======================================================================
def random_forest_importance(X: pd.DataFrame, y: pd.Series,
                             n_estimators: int = 200):
    """
    Fit a Random Forest and rank features by Gini importance.

    Returns
    -------
    ranked : pd.DataFrame  ``["feature", "importance"]``
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X, y)
    ranked = (
        pd.DataFrame({
            "feature": X.columns,
            "importance": rf.feature_importances_,
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return ranked, ranked["feature"].tolist()


# ======================================================================
# 4. LASSO (L1-regularised Logistic Regression)
# ======================================================================
def lasso_importance(X: pd.DataFrame, y: pd.Series):
    """
    Fit a multinomial logistic regression with L1 penalty and rank features
    by the maximum absolute coefficient across all classes.

    Returns
    -------
    ranked : pd.DataFrame  ``["feature", "coef_abs_max"]``
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(
            penalty="l1",
            solver="saga",
            max_iter=5000,
            random_state=RANDOM_SEED,
            C=1.0,
        )
        lr.fit(X, y)

    # coef_ shape: (n_classes, n_features) for multinomial
    coef_abs = np.abs(lr.coef_).max(axis=0)
    ranked = (
        pd.DataFrame({"feature": X.columns, "coef_abs_max": coef_abs})
        .sort_values("coef_abs_max", ascending=False)
        .reset_index(drop=True)
    )
    return ranked, ranked["feature"].tolist()


# ======================================================================
# 5. Recursive Feature Elimination (RFE) with linear SVM
# ======================================================================
def rfe_svm(X: pd.DataFrame, y: pd.Series, n_features_to_select: int = 50):
    """
    Recursive Feature Elimination using a linear SVM as the estimator.

    Parameters
    ----------
    n_features_to_select : int
        Target number of features to keep.

    Returns
    -------
    ranked : pd.DataFrame  ``["feature", "rfe_rank"]``
        rank 1 = selected, higher = eliminated earlier.
    selected : list[str]
        Features with rank == 1.
    """
    svc = SVC(kernel="linear", random_state=RANDOM_SEED)
    n_select = min(n_features_to_select, X.shape[1])
    rfe = RFE(estimator=svc, n_features_to_select=n_select, step=5)
    rfe.fit(X, y)

    ranked = (
        pd.DataFrame({"feature": X.columns, "rfe_rank": rfe.ranking_})
        .sort_values("rfe_rank")
        .reset_index(drop=True)
    )
    selected = ranked.loc[ranked["rfe_rank"] == 1, "feature"].tolist()
    return ranked, selected


# ======================================================================
# Convenience wrapper
# ======================================================================
def run_all_supervised(X_scaled: pd.DataFrame, y: pd.Series,
                       rfe_target: int = 50):
    """
    Run every supervised method and return a dict of results.

    Parameters
    ----------
    X_scaled : pd.DataFrame
        Standardised feature matrix.
    y : pd.Series
        Group labels.
    rfe_target : int
        Number of features for RFE to keep.

    Returns
    -------
    results : dict
        Keys are method names; values are dicts with ``"ranked"`` and
        ``"selected"`` (ordered list of feature names, best first).
    """
    results = {}

    # ANOVA F-test
    ranked, selected = anova_f_test(X_scaled, y)
    results["ANOVA F-test"] = {"ranked": ranked, "selected": selected}
    print(f"    ANOVA F-test: ranked {len(selected)} features")

    # Mutual Information
    ranked, selected = mutual_information(X_scaled, y)
    results["Mutual Information"] = {"ranked": ranked, "selected": selected}
    print(f"    Mutual Information: ranked {len(selected)} features")

    # Random Forest
    ranked, selected = random_forest_importance(X_scaled, y)
    results["Random Forest"] = {"ranked": ranked, "selected": selected}
    print(f"    Random Forest: ranked {len(selected)} features")

    # LASSO
    ranked, selected = lasso_importance(X_scaled, y)
    results["LASSO (L1)"] = {"ranked": ranked, "selected": selected}
    print(f"    LASSO (L1): ranked {len(selected)} features")

    # RFE-SVM
    ranked, selected = rfe_svm(X_scaled, y, n_features_to_select=rfe_target)
    results["RFE-SVM"] = {"ranked": ranked, "selected": selected}
    print(f"    RFE-SVM: selected {len(selected)} features")

    return results
