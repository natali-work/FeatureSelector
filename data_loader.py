"""
Data loading and preprocessing for the feature selection pipeline.

Reads CSV plate files from a dataset directory, assigns toxin group labels
(A / B / C) and labels control samples as group D.
"""

import os
import warnings

import numpy as np
import pandas as pd

from config import COMPOUND_TO_GROUP, METADATA_COLUMNS, METADATA_PREFIXES


def _is_metadata_column(col_name: str) -> bool:
    """Return True if the column is metadata (not a numeric feature)."""
    if col_name in METADATA_COLUMNS:
        return True
    for prefix in METADATA_PREFIXES:
        if col_name.startswith(prefix):
            return True
    return False


def load_dataset(dataset_path: str):
    """
    Load all CSV plate files from *dataset_path*, clean the data, and return
    the feature matrix, group labels, and metadata.

    Steps
    -----
    1. Read every ``*.csv`` file in the directory and concatenate them.
    2. Assign control samples (Compound starting with ``ctrl``) to group D.
    3. Map each remaining ``Compound`` value to its toxin group (A / B / C).
    4. Separate numeric feature columns from metadata columns.
    5. Drop feature columns that are >50 % NaN.
    6. Impute remaining NaN values with column median.

    Parameters
    ----------
    dataset_path : str
        Path to the directory containing CSV plate files.

    Returns
    -------
    X : pd.DataFrame
        Cleaned feature matrix (samples x features), all numeric.
    y : pd.Series
        Group labels aligned with *X* (values: ``"A"``, ``"B"``, ``"C"``, ``"D"``).
    metadata : pd.DataFrame
        Metadata columns aligned with *X* (Compound, Concentration, etc.).
    """
    # ------------------------------------------------------------------
    # 1. Read and concatenate all CSVs
    # ------------------------------------------------------------------
    csv_files = sorted(
        f for f in os.listdir(dataset_path) if f.lower().endswith(".csv")
    )
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_path}")

    frames = []
    for fname in csv_files:
        fpath = os.path.join(dataset_path, fname)
        df = pd.read_csv(fpath)
        df["_source_file"] = fname  # track origin for debugging
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    print(f"  Loaded {len(csv_files)} plates -> {len(data)} rows, "
          f"{data.shape[1]} columns")

    # ------------------------------------------------------------------
    # 2. Identify control samples and assign group D
    # ------------------------------------------------------------------
    if "Compound" not in data.columns:
        raise KeyError("'Compound' column not found in the dataset")

    # Drop rows with missing Compound
    data = data.dropna(subset=["Compound"]).copy()
    is_control = data["Compound"].astype(str).str.lower().str.startswith("ctrl")

    # ------------------------------------------------------------------
    # 3. Map compounds to groups (controls -> D, toxins -> A/B/C)
    # ------------------------------------------------------------------
    data["Group"] = data["Compound"].str.lower().map(COMPOUND_TO_GROUP)
    data.loc[is_control, "Group"] = "D"

    unknown = data[data["Group"].isna()]["Compound"].unique()
    if len(unknown) > 0:
        warnings.warn(
            f"Compounds not mapped to any group (dropped): {unknown}"
        )
        data = data.dropna(subset=["Group"])

    n_controls = is_control.sum()
    print(f"  Control samples assigned to group D: {n_controls}")

    print(f"  Samples per group:\n{data['Group'].value_counts().to_string()}")

    # ------------------------------------------------------------------
    # 4. Separate features from metadata
    # ------------------------------------------------------------------
    feature_cols = [
        c for c in data.columns
        if not _is_metadata_column(c) and c not in ("Group", "_source_file")
    ]

    metadata_cols = [
        c for c in data.columns if _is_metadata_column(c) or c == "_source_file"
    ]

    X = data[feature_cols].copy()
    metadata = data[metadata_cols].copy()
    metadata["Group"] = data["Group"].values
    y = data["Group"].copy()

    # ------------------------------------------------------------------
    # 5. Coerce to numeric and drop mostly-NaN columns
    # ------------------------------------------------------------------
    X = X.apply(pd.to_numeric, errors="coerce")

    nan_frac = X.isna().mean()
    bad_cols = nan_frac[nan_frac > 0.5].index.tolist()
    if bad_cols:
        print(f"  Dropping {len(bad_cols)} columns with >50% NaN: {bad_cols}")
        X = X.drop(columns=bad_cols)

    # Also drop columns with zero variance (constant)
    const_cols = X.columns[X.nunique() <= 1].tolist()
    if const_cols:
        print(f"  Dropping {len(const_cols)} constant columns")
        X = X.drop(columns=const_cols)

    # ------------------------------------------------------------------
    # 6. Impute remaining NaN with column median
    # ------------------------------------------------------------------
    if X.isna().any().any():
        medians = X.median()
        X = X.fillna(medians)
        print(f"  Imputed remaining NaN with column medians")

    # Drop any rows that are still fully NaN (shouldn't happen, but safe)
    valid_rows = X.notna().any(axis=1)
    X = X[valid_rows]
    y = y.loc[X.index]
    metadata = metadata.loc[X.index]

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    metadata = metadata.reset_index(drop=True)

    print(f"  Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y, metadata
