"""Visualization utilities for Project 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_output_dir(output_dir: str | Path) -> Path:
    """Create output directory if it does not exist."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def plot_class_distribution(dataframe: pd.DataFrame, target_column: str, output_dir: str = "outputs") -> Path:
    """Plot class count distribution to understand dataset balance."""

    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    output_path = _ensure_output_dir(output_dir)
    figure_path = output_path / "class_distribution.png"

    class_counts = dataframe[target_column].value_counts()

    plt.figure(figsize=(8, 5))
    class_counts.plot(kind="bar", color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.title("Class Distribution")
    plt.xlabel(target_column)
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()

    return figure_path


def plot_feature_scatter(
    dataframe: pd.DataFrame,
    target_column: str,
    output_dir: str = "outputs",
) -> Path:
    """Create a 2D scatter plot for quick feature relationship insight."""

    output_path = _ensure_output_dir(output_dir)
    figure_path = output_path / "feature_scatter.png"

    # Use first two numerical features for a clean beginner-friendly chart.
    feature_columns = [column for column in dataframe.columns if column != target_column]
    if len(feature_columns) < 2:
        raise ValueError("At least two feature columns are required for scatter visualization.")

    x_feature, y_feature = feature_columns[0], feature_columns[1]

    classes = dataframe[target_column].unique()
    colors = plt.cm.Set1(np.linspace(0, 1, len(classes)))

    plt.figure(figsize=(8, 6))
    for current_class, color in zip(classes, colors):
        subset = dataframe[dataframe[target_column] == current_class]
        plt.scatter(
            subset[x_feature],
            subset[y_feature],
            label=str(current_class),
            color=color,
            alpha=0.8,
            edgecolor="k",
        )

    plt.title(f"{x_feature} vs {y_feature}")
    plt.xlabel(x_feature)
    plt.ylabel(y_feature)
    plt.legend(title=target_column)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()

    return figure_path


def plot_confusion_matrix(
    conf_matrix: np.ndarray,
    class_names: list[str],
    model_name: str,
    output_dir: str = "outputs",
) -> Path:
    """Visualize confusion matrix for model performance interpretation."""

    output_path = _ensure_output_dir(output_dir)
    figure_path = output_path / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"

    plt.figure(figsize=(6, 5))
    plt.imshow(conf_matrix, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    threshold = conf_matrix.max() / 2.0
    for row_index in range(conf_matrix.shape[0]):
        for column_index in range(conf_matrix.shape[1]):
            plt.text(
                column_index,
                row_index,
                format(conf_matrix[row_index, column_index], "d"),
                ha="center",
                color="white" if conf_matrix[row_index, column_index] > threshold else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()

    return figure_path
