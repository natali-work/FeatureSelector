"""
Visualization helpers for the feature selection pipeline.

All ``plot_*`` functions save figures to disk and optionally return the
matplotlib Figure so callers can display or further customize them.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from config import RESULTS_DIR

# Consistent palette for all groups (A–C = toxins, D = controls)
GROUP_PALETTE = {"A": "#e74c3c", "B": "#2ecc71", "C": "#3498db", "D": "#9b59b6"}
GROUP_ORDER = ["A", "B", "C", "D"]


def _ensure_results_dir(dataset_name: str) -> str:
    """Create and return the results sub-directory for a dataset."""
    out = os.path.join(RESULTS_DIR, dataset_name)
    os.makedirs(out, exist_ok=True)
    return out


# ------------------------------------------------------------------
# 1. PCA 2-D scatter
# ------------------------------------------------------------------
def plot_pca_2d(X: pd.DataFrame, y: pd.Series, title: str,
                dataset_name: str, filename: str = "pca_2d.png"):
    """2-D PCA scatter coloured by toxin group."""
    out_dir = _ensure_results_dir(dataset_name)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    ev = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(8, 6))
    for grp in GROUP_ORDER:
        mask = y == grp
        if not mask.any():
            continue
        label = "Control" if grp == "D" else f"Group {grp}"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=label, alpha=0.6, s=30,
                   color=GROUP_PALETTE[grp], edgecolors="w", linewidths=0.3)
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=150)
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 2. UMAP 2-D scatter
# ------------------------------------------------------------------
def plot_umap_2d(X: pd.DataFrame, y: pd.Series, title: str,
                 dataset_name: str, filename: str = "umap_2d.png"):
    """2-D UMAP scatter coloured by toxin group."""
    import umap  # imported here so the rest of the module works without it

    out_dir = _ensure_results_dir(dataset_name)
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
    coords = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    for grp in GROUP_ORDER:
        mask = y == grp
        if not mask.any():
            continue
        label = "Control" if grp == "D" else f"Group {grp}"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=label, alpha=0.6, s=30,
                   color=GROUP_PALETTE[grp], edgecolors="w", linewidths=0.3)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=150)
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 3. Feature importance horizontal bar chart
# ------------------------------------------------------------------
def plot_feature_importance(ranked_df: pd.DataFrame, score_col: str,
                            method_name: str, dataset_name: str,
                            top_n: int = 20):
    """
    Horizontal bar chart of the top-N features for a given method.

    Parameters
    ----------
    ranked_df : pd.DataFrame
        Must contain ``"feature"`` and one numeric score column.
    score_col : str
        Column name to plot (e.g. ``"f_score"``, ``"importance"``).
    method_name : str
        Used in the title and filename.
    dataset_name : str
        ``"t"`` or ``"e"``.
    top_n : int
        Number of bars.
    """
    out_dir = _ensure_results_dir(dataset_name)
    df = ranked_df.head(top_n).iloc[::-1]  # reverse for horizontal bars

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.3)))
    ax.barh(df["feature"], df[score_col], color="#3498db", edgecolor="w")
    ax.set_xlabel(score_col)
    ax.set_title(f"{method_name} – Top {top_n} Features (dataset {dataset_name})")
    fig.tight_layout()
    safe_name = method_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(os.path.join(out_dir, f"importance_{safe_name}.png"), dpi=150)
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 4. Comparison grouped bar chart
# ------------------------------------------------------------------
def plot_comparison_table(summary_df: pd.DataFrame, dataset_name: str):
    """
    Grouped bar chart: silhouette score and CV accuracy for each method,
    with separate groups for each top_k value.
    """
    out_dir = _ensure_results_dir(dataset_name)

    top_k_values = sorted(summary_df["top_k"].unique())

    for k in top_k_values:
        sub = summary_df[summary_df["top_k"] == k].copy()
        sub = sub.sort_values("cv_accuracy_mean", ascending=False)

        fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(sub) * 0.45)))

        # Silhouette
        colors = [
            "#e67e22" if cat == "unsupervised" else "#2980b9"
            for cat in sub["category"]
        ]
        axes[0].barh(sub["method"], sub["silhouette"], color=colors,
                      edgecolor="w")
        axes[0].set_xlabel("Silhouette Score")
        axes[0].set_title(f"Silhouette (top {k})")

        # CV Accuracy
        axes[1].barh(sub["method"], sub["cv_accuracy_mean"], color=colors,
                      edgecolor="w", xerr=sub["cv_accuracy_std"], capsize=3)
        axes[1].set_xlabel("CV Accuracy")
        axes[1].set_title(f"CV Accuracy (top {k})")

        # Legend for category colours
        from matplotlib.patches import Patch
        legend_elems = [
            Patch(facecolor="#2980b9", label="Supervised"),
            Patch(facecolor="#e67e22", label="Unsupervised"),
        ]
        axes[1].legend(handles=legend_elems, loc="lower right")

        fig.suptitle(f"Method Comparison – Dataset {dataset_name} (top {k})",
                     fontsize=13, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"comparison_top{k}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------
# 5. Correlation heat-map of selected features
# ------------------------------------------------------------------
def plot_correlation_heatmap(X: pd.DataFrame, features: list[str],
                             title: str, dataset_name: str,
                             filename: str = "correlation_heatmap.png"):
    """
    Seaborn heat-map of Pearson correlations among *features*.
    """
    out_dir = _ensure_results_dir(dataset_name)
    corr = X[features].corr()

    fig, ax = plt.subplots(figsize=(max(8, len(features) * 0.4),
                                    max(6, len(features) * 0.35)))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax,
                xticklabels=True, yticklabels=True)
    ax.set_title(title)
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 6. Consensus feature overlap bar
# ------------------------------------------------------------------
def plot_consensus(consensus_df: pd.DataFrame, dataset_name: str,
                   filename: str = "consensus_features.png"):
    """Bar chart showing how many methods selected each consensus feature."""
    if consensus_df.empty:
        return None
    out_dir = _ensure_results_dir(dataset_name)

    df = consensus_df.sort_values("n_methods", ascending=True).tail(30)
    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.35)))
    ax.barh(df["feature"], df["n_methods"], color="#1abc9c", edgecolor="w")
    ax.set_xlabel("Number of methods selecting this feature")
    ax.set_title(f"Consensus Features – Dataset {dataset_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig
