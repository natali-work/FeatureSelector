"""
Configuration for the feature selection pipeline.
"""

# ---------------------------------------------------------------------------
# Toxin-to-group mapping
# ---------------------------------------------------------------------------
COMPOUND_TO_GROUP = {
    # Group A
    "for": "A",
    "ota": "A",
    "nkh": "A",
    # Group B
    "tam": "B",
    "mau": "B",
    "mar": "B",
    "marg": "B",
    # Group C
    "afb": "C",
    "afb1": "C",
    "afg": "C",
    "afg1": "C",
    "ste": "C",
}

GROUP_NAMES = {"A": "Group A", "B": "Group B", "C": "Group C", "D": "Control"}

# ---------------------------------------------------------------------------
# Metadata columns to exclude from feature matrix
# These are matched exactly or by prefix (for "Unnamed:" columns).
# ---------------------------------------------------------------------------
METADATA_COLUMNS = [
    "Row",
    "Column",
    "Plane",
    "Timepoint",
    "Number of Analyzed Fields",
    "Height [µm]",
    "Time [s]",
    "Temperature",
    "Target Temperature",
    "CO2",
    "Target CO2",
    "Compound",
    "Concentration",
    "Cell Type",
    "Cell Count",
    "Cell_id",
    "PC",
]

# Any column whose name starts with one of these prefixes is also metadata.
METADATA_PREFIXES = ["Unnamed:"]

# ---------------------------------------------------------------------------
# Dataset paths (relative to the project root)
# ---------------------------------------------------------------------------
DATASET_PATHS = {
    "t": "t",
    "e": "e",
}

# ---------------------------------------------------------------------------
# Feature selection parameters
# ---------------------------------------------------------------------------
TOP_K_VALUES = [20, 50]          # Number of top features to evaluate
RANDOM_SEED = 42
CV_FOLDS = 5                     # Stratified cross-validation folds
CORRELATION_THRESHOLD = 0.95     # |r| above this triggers removal
VARIANCE_PERCENTILE = 10         # Drop features below this percentile of variance
PCA_VARIANCE_EXPLAINED = 0.95    # Cumulative variance target for PCA loadings

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
RESULTS_DIR = "results"
