"""
=============================================================================
data_pipeline.py  ·  Kaggle Success Factor Predictor — ADS Project 2
=============================================================================
Role:
    This module is the sole gateway between raw CSV data and the model.
    It handles:
      1. Loading 'kaggle_success_100k.csv' from the data/ directory.
      2. Selecting and validating the 14 predictor features.
      3. Encoding categorical variables (author_tier, programming_language,
         primary_topic) via LabelEncoder.
      4. Encoding the target variable (medal: None/Bronze/Silver/Gold → 0-3).
      5. Returning clean X (features) and y (target) arrays ready for training,
         as well as the fitted encoders for re-use in inference time.

Usage:
    from src.data_pipeline import load_and_prepare_data
    X, y, encoders, feature_names = load_and_prepare_data()

Separation of Concerns:
    This file contains ONLY data logic. No model training, no UI code.
=============================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "kaggle_success_100k.csv")

# The 14 predictor features used by the Random Forest model
FEATURE_COLUMNS = [
    "quality_score",
    "engagement_rate",
    "visualization_count",
    "views",
    "upvotes",
    "comments_count",
    "fork_count",
    "code_lines",
    "markdown_ratio",
    "execution_time_seconds",
    "author_followers",
    "author_tier",          # categorical → encoded
    "programming_language", # categorical → encoded
    "primary_topic",        # categorical → encoded
]

TARGET_COLUMN = "medal"

# Medal class mapping (ordinal: None < Bronze < Silver < Gold)
MEDAL_MAP = {"None": 0, "Bronze": 1, "Silver": 2, "Gold": 3}
MEDAL_REVERSE = {v: k for k, v in MEDAL_MAP.items()}

# Categorical columns that need encoding
CATEGORICAL_COLS = ["author_tier", "programming_language", "primary_topic"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_prepare_data(data_path: str = DATA_PATH):
    """
    Load the Kaggle dataset, clean it, and engineer features.

    Parameters
    ----------
    data_path : str
        Absolute path to the raw CSV file.

    Returns
    -------
    X : pd.DataFrame
        Cleaned feature matrix (14 columns, numeric).
    y : pd.Series
        Encoded target (0=None, 1=Bronze, 2=Silver, 3=Gold).
    encoders : dict[str, LabelEncoder]
        Fitted LabelEncoders keyed by column name (including 'medal').
    feature_names : list[str]
        Ordered list of the 14 feature column names.
    """
    print(f"[data_pipeline] Loading data from: {data_path}")
    df = _load_raw(data_path)
    df = _filter_notebooks(df)
    df = _clean(df)
    df, encoders = _encode(df)
    X, y = _split_xy(df)
    print(f"[data_pipeline] Dataset ready → X: {X.shape}, y: {y.shape}")
    return X, y, encoders, FEATURE_COLUMNS


def prepare_single_input(user_input: dict, encoders: dict) -> pd.DataFrame:
    """
    Transform a single prediction request (dict from the UI) into a
    model-ready DataFrame using the already-fitted encoders.

    Parameters
    ----------
    user_input : dict
        Keys must match FEATURE_COLUMNS. Categoricals are raw strings.
    encoders : dict[str, LabelEncoder]
        Fitted encoders from load_and_prepare_data().

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame ready for model.predict().
    """
    row = dict(user_input)  # copy
    for col in CATEGORICAL_COLS:
        le = encoders[col]
        val = row[col]
        if val not in le.classes_:
            # Fallback to the most common class if unseen label
            val = le.classes_[0]
        row[col] = le.transform([val])[0]
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def get_medal_label(encoded: int) -> str:
    """Return human-readable medal name from encoded integer."""
    return MEDAL_REVERSE.get(int(encoded), "None")


def get_feature_columns() -> list:
    """Return the ordered list of the 14 feature column names."""
    return list(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _load_raw(path: str) -> pd.DataFrame:
    """Read CSV into DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Place 'kaggle_success_100k.csv' inside the data/ directory."
        )
    return pd.read_csv(path, low_memory=False)


def _filter_notebooks(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only notebook rows (content_type == 'notebook')."""
    if "content_type" in df.columns:
        df = df[df["content_type"] == "notebook"].copy()
        print(f"[data_pipeline] After notebook filter: {len(df):,} rows")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Ensure all required columns are present.
    2. Fill NaN in the target with 'None'.
    3. Map string medal values to their integer codes.
    4. Drop rows with NaN in numeric feature columns.
    5. Clip outliers using the 99th percentile for numeric features.
    """
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")

    df = df[required].copy()

    # Target
    df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna("None").astype(str)

    # Numeric features — drop NaN rows
    numeric_feats = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLS]
    df.dropna(subset=numeric_feats, inplace=True)

    # Clip outliers at 99th percentile for numeric columns
    for col in numeric_feats:
        p99 = df[col].quantile(0.99)
        df[col] = df[col].clip(upper=p99)

    print(f"[data_pipeline] After cleaning: {len(df):,} rows")
    return df


def _encode(df: pd.DataFrame):
    """
    Label-encode categorical feature columns and the target column.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with encoded values.
    encoders : dict[str, LabelEncoder]
        One encoder per categorical + 'medal'.
    """
    encoders = {}

    # Encode feature categoricals
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("Unknown").astype(str)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Encode target
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(
        lambda x: MEDAL_MAP.get(x, 0)
    )

    return df, encoders


def _split_xy(df: pd.DataFrame):
    """Split into feature matrix X and target series y."""
    X = df[FEATURE_COLUMNS].reset_index(drop=True)
    y = df[TARGET_COLUMN].reset_index(drop=True)
    return X, y
