"""Model training and evaluation utilities for Project 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ModelResult:
    """Store the trained model and its evaluation artifacts."""

    model_name: str
    estimator: object
    accuracy: float
    confusion_mat: np.ndarray
    report: str


def get_models(random_state: int = 42) -> Dict[str, object]:
    """Create a dictionary of candidate classification models."""

    return {
        "Logistic Regression": LogisticRegression(max_iter=300, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=random_state,
        ),
    }


def train_and_evaluate_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    class_names: list[str],
) -> dict[str, ModelResult]:
    """Train each model and evaluate on the test set."""

    results: dict[str, ModelResult] = {}

    for model_name, model in get_models().items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        accuracy = accuracy_score(y_test, predictions)
        conf_matrix = confusion_matrix(y_test, predictions)
        report = classification_report(
            y_test,
            predictions,
            target_names=class_names,
            zero_division=0,
        )

        results[model_name] = ModelResult(
            model_name=model_name,
            estimator=model,
            accuracy=accuracy,
            confusion_mat=conf_matrix,
            report=report,
        )

    return results


def select_best_model(results: dict[str, ModelResult]) -> ModelResult:
    """Select the model with the highest accuracy score."""

    if not results:
        raise ValueError("No model results available for selection.")

    return max(results.values(), key=lambda item: item.accuracy)


def predict_samples(model: object, sample_data: pd.DataFrame) -> np.ndarray:
    """Generate predictions for provided sample feature rows."""

    if sample_data.empty:
        raise ValueError("Sample data for prediction cannot be empty.")

    return model.predict(sample_data)
