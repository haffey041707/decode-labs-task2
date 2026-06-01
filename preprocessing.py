"""Data loading and preprocessing utilities for Project 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


@dataclass
class PreparedData:
    """Container for all preprocessed artifacts used in model training."""

    features: pd.DataFrame
    target: pd.Series
    feature_names: list[str]
    target_name: str
    class_names: list[str]
    label_encoder: LabelEncoder | None


class PreprocessingError(Exception):
    """Raised when preprocessing fails due to invalid input data."""


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load dataset from CSV with friendly error handling."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {path}")

    try:
        dataframe = pd.read_csv(path)
    except Exception as exc:  # pylint: disable=broad-except
        raise PreprocessingError(f"Failed to read dataset from {path}: {exc}") from exc

    if dataframe.empty:
        raise PreprocessingError("Loaded dataset is empty. Please provide a valid dataset.")

    return dataframe


def validate_columns(dataframe: pd.DataFrame, target_column: str) -> None:
    """Validate that required columns exist in the dataset."""

    if target_column not in dataframe.columns:
        raise PreprocessingError(
            f"Target column '{target_column}' does not exist. "
            f"Available columns: {list(dataframe.columns)}"
        )


def preprocess_data(dataframe: pd.DataFrame, target_column: str) -> PreparedData:
    """Prepare features and target for model training."""

    validate_columns(dataframe, target_column)

    # Drop rows with missing values for a clean beginner-friendly pipeline.
    cleaned_df = dataframe.dropna().copy()
    if cleaned_df.empty:
        raise PreprocessingError("Dataset has no rows after dropping missing values.")

    features = cleaned_df.drop(columns=[target_column])
    target = cleaned_df[target_column]

    # Encode target labels only when they are non-numeric strings/categories.
    class_names: list[str]
    label_encoder: LabelEncoder | None = None
    if not is_numeric_dtype(target):
        label_encoder = LabelEncoder()
        target = pd.Series(label_encoder.fit_transform(target), index=target.index)
        class_names = list(label_encoder.classes_)
    else:
        unique_classes = sorted(target.unique())
        class_names = [str(class_label) for class_label in unique_classes]

    return PreparedData(
        features=features,
        target=target,
        feature_names=list(features.columns),
        target_name=target_column,
        class_names=class_names,
        label_encoder=label_encoder,
    )


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split feature and target data into train/test sets."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
