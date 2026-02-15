"""
Feature Selection Pipeline – main entry point.

Usage
-----
    python main.py              # process both datasets (t and e)
    python main.py --dataset t  # process only dataset t
    python main.py --dataset e  # process only dataset e

Outputs are saved under ``results/<dataset>/``.
"""

import argparse
import os
import sys

import pandas as pd
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

from comparison import compare_methods, consensus_features
from config import DATASET_PATHS, RESULTS_DIR, TOP_K_VALUES
from data_loader import load_dataset
from supervised import run_all_supervised
from unsupervised import run_all_unsupervised
from visualize import (
    plot_comparison_table,
    plot_consensus,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_pca_2d,
    plot_umap_2d,
)


# Score column names produced by each method's ranked DataFrame
_SCORE_COLUMNS = {
    "Variance Threshold": "variance",
    "PCA Loadings": "loading_score",
    "Correlation Filtering": "variance",
    "ANOVA F-test": "f_score",
    "Mutual Information": "mi_score",
    "Random Forest": "importance",
    "LASSO (L1)": "coef_abs_max",
    "RFE-SVM": "rfe_rank",
}


def process_dataset(name: str, path: str):
    """Run the full feature-selection pipeline on one dataset."""
    print(f"\n{'='*60}")
    print(f"  Processing dataset: {name}  ({path})")
    print(f"{'='*60}")

    # 1. Load & clean --------------------------------------------------
    print("\n[1/6] Loading data …")
    X_raw, y, metadata = load_dataset(path)

    # 2. Scale ---------------------------------------------------------
    print("\n[2/6] Scaling features (StandardScaler) …")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_raw),
        columns=X_raw.columns,
    )

    # 3. Unsupervised selection ----------------------------------------
    print("\n[3/6] Running unsupervised feature selection …")
    unsup_results = run_all_unsupervised(X_scaled)

    # 4. Supervised selection ------------------------------------------
    print("\n[4/6] Running supervised feature selection …")
    sup_results = run_all_supervised(X_scaled, y)

    # 5. Compare -------------------------------------------------------
    print("\n[5/6] Comparing methods …")
    all_results = {**unsup_results, **sup_results}
    summary = compare_methods(X_scaled, y, all_results)
    consensus = consensus_features(all_results, top_k=50, min_methods=3)

    # Pretty-print summary
    print("\n  --- Method Comparison ---")
    print(tabulate(summary, headers="keys", tablefmt="simple", showindex=False))

    if not consensus.empty:
        print(f"\n  --- Consensus Features (in top-50 of >=3 methods) ---")
        print(tabulate(consensus.head(30), headers="keys",
                       tablefmt="simple", showindex=False))

    # 6. Visualize & save ----------------------------------------------
    print("\n[6/6] Generating visualizations and saving results …")
    out_dir = os.path.join(RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    # a) PCA / UMAP on ALL features
    plot_pca_2d(X_scaled, y,
                title=f"PCA – All Features (dataset {name})",
                dataset_name=name, filename="pca_all_features.png")
    plot_umap_2d(X_scaled, y,
                 title=f"UMAP – All Features (dataset {name})",
                 dataset_name=name, filename="umap_all_features.png")

    # b) PCA / UMAP on the BEST method's top-20 features
    if not summary.empty:
        best_row = summary.sort_values("cv_accuracy_mean",
                                       ascending=False).iloc[0]
        best_method = best_row["method"]
        best_k = int(best_row["top_k"])
        best_features = all_results[best_method]["selected"][:best_k]
        best_features = [f for f in best_features if f in X_scaled.columns]

        if len(best_features) >= 2:
            plot_pca_2d(
                X_scaled[best_features], y,
                title=f"PCA – {best_method} top-{best_k} (dataset {name})",
                dataset_name=name,
                filename=f"pca_best_{best_method.lower().replace(' ','_')}.png",
            )
            plot_umap_2d(
                X_scaled[best_features], y,
                title=f"UMAP – {best_method} top-{best_k} (dataset {name})",
                dataset_name=name,
                filename=f"umap_best_{best_method.lower().replace(' ','_')}.png",
            )

    # c) Feature importance bar charts for every method
    for method_name, result in all_results.items():
        score_col = _SCORE_COLUMNS.get(method_name)
        if score_col and score_col in result["ranked"].columns:
            plot_feature_importance(
                result["ranked"], score_col, method_name, name, top_n=20,
            )

    # d) Comparison bar charts
    plot_comparison_table(summary, name)

    # e) Correlation heatmap of consensus features
    if not consensus.empty:
        top_consensus = consensus["feature"].head(20).tolist()
        valid = [f for f in top_consensus if f in X_scaled.columns]
        if len(valid) >= 2:
            plot_correlation_heatmap(
                X_scaled, valid,
                title=f"Correlation of Top Consensus Features (dataset {name})",
                dataset_name=name,
            )
        plot_consensus(consensus, name)

    # f) Save CSVs
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    consensus.to_csv(os.path.join(out_dir, "consensus_features.csv"),
                     index=False)

    for method_name, result in all_results.items():
        safe = method_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        result["ranked"].to_csv(
            os.path.join(out_dir, f"features_{safe}.csv"), index=False
        )

    print(f"\n  All results saved to: {out_dir}/")
    return summary, consensus


def main():
    parser = argparse.ArgumentParser(
        description="Feature selection pipeline for toxin group classification"
    )
    parser.add_argument(
        "--dataset", choices=["t", "e", "both"], default="both",
        help="Which dataset to process (default: both)",
    )
    args = parser.parse_args()

    datasets = (
        list(DATASET_PATHS.items()) if args.dataset == "both"
        else [(args.dataset, DATASET_PATHS[args.dataset])]
    )

    all_summaries = {}
    for ds_name, ds_path in datasets:
        summary, consensus = process_dataset(ds_name, ds_path)
        all_summaries[ds_name] = summary

    # Final cross-dataset summary
    if len(all_summaries) > 1:
        print(f"\n{'='*60}")
        print("  Cross-Dataset Best Methods")
        print(f"{'='*60}")
        for ds_name, summary in all_summaries.items():
            if summary.empty:
                continue
            best = summary.sort_values("cv_accuracy_mean",
                                       ascending=False).iloc[0]
            print(f"  Dataset {ds_name}: {best['method']} (top-{best['top_k']}) "
                  f"-> CV Acc = {best['cv_accuracy_mean']:.4f}, "
                  f"Silhouette = {best['silhouette']:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
