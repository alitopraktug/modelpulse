"""Model performance calculation and comparison utilities for ModelPulse."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

TaskType = Literal["auto", "classification", "regression"]

_HIGHER_IS_BETTER = {
    "Accuracy": True,
    "Balanced Accuracy": True,
    "Precision (weighted)": True,
    "Recall (weighted)": True,
    "F1 Score (weighted)": True,
    "ROC AUC": True,
    "MAE": False,
    "RMSE": False,
    "R²": True,
}


def _validate_columns(
    data: pd.DataFrame,
    target_column: str,
    prediction_column: str,
    probability_column: str | None,
    dataset_name: str,
) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{dataset_name} dataset must be a pandas DataFrame.")
    required = [target_column, prediction_column]
    if probability_column:
        required.append(probability_column)
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} dataset is missing performance column(s): {', '.join(missing)}."
        )


def infer_task_type(target: pd.Series) -> Literal["classification", "regression"]:
    """Infer whether a target represents classification or regression."""

    clean = target.dropna()
    if clean.empty:
        raise ValueError("Target column has no non-missing values.")
    if not pd.api.types.is_numeric_dtype(clean.dtype):
        return "classification"
    unique_count = clean.nunique()
    values = clean.to_numpy(dtype=float)
    integer_like = np.allclose(values, np.round(values))
    if integer_like and unique_count <= max(20, int(np.sqrt(len(clean)))):
        return "classification"
    return "regression"


def _aligned_values(
    data: pd.DataFrame,
    target_column: str,
    prediction_column: str,
    probability_column: str | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series | None]:
    columns = [target_column, prediction_column]
    if probability_column:
        columns.append(probability_column)
    clean = data[columns].dropna()
    if clean.empty:
        raise ValueError("No complete target and prediction rows are available for evaluation.")
    probability = clean[probability_column] if probability_column else None
    return clean[target_column], clean[prediction_column], probability


def calculate_classification_metrics(
    target: pd.Series,
    prediction: pd.Series,
    probability: pd.Series | None = None,
) -> dict[str, float]:
    """Calculate robust binary or multiclass classification metrics."""

    if len(target) != len(prediction):
        raise ValueError("Target and prediction series must have equal length.")
    if target.empty:
        raise ValueError("Classification metrics require at least one observation.")

    metrics = {
        "Accuracy": float(accuracy_score(target, prediction)),
        "Balanced Accuracy": float(balanced_accuracy_score(target, prediction)),
        "Precision (weighted)": float(
            precision_score(target, prediction, average="weighted", zero_division=0)
        ),
        "Recall (weighted)": float(
            recall_score(target, prediction, average="weighted", zero_division=0)
        ),
        "F1 Score (weighted)": float(
            f1_score(target, prediction, average="weighted", zero_division=0)
        ),
    }
    if probability is not None:
        unique_classes = pd.Series(target).nunique()
        if unique_classes == 2:
            probability_values = pd.to_numeric(probability, errors="coerce")
            if probability_values.isna().any():
                raise ValueError("Probability column must contain valid numerical values.")
            if not probability_values.between(0.0, 1.0).all():
                raise ValueError("Probability values must be between 0 and 1.")
            metrics["ROC AUC"] = float(roc_auc_score(target, probability_values))
    return metrics


def calculate_regression_metrics(
    target: pd.Series,
    prediction: pd.Series,
) -> dict[str, float]:
    """Calculate common regression performance metrics."""

    if len(target) != len(prediction):
        raise ValueError("Target and prediction series must have equal length.")
    if len(target) < 2:
        raise ValueError("Regression metrics require at least two observations.")
    target_numeric = pd.to_numeric(target, errors="coerce")
    prediction_numeric = pd.to_numeric(prediction, errors="coerce")
    if target_numeric.isna().any() or prediction_numeric.isna().any():
        raise ValueError("Regression target and prediction columns must be numerical.")
    return {
        "MAE": float(mean_absolute_error(target_numeric, prediction_numeric)),
        "RMSE": float(np.sqrt(mean_squared_error(target_numeric, prediction_numeric))),
        "R²": float(r2_score(target_numeric, prediction_numeric)),
    }


def _metric_severity(degradation_fraction: float) -> str:
    if degradation_fraction >= 0.15:
        return "High"
    if degradation_fraction >= 0.05:
        return "Medium"
    return "Low"


def _degradation_fraction(metric: str, reference_value: float, current_value: float) -> float:
    delta = current_value - reference_value
    adverse_delta = -delta if _HIGHER_IS_BETTER[metric] else delta
    if adverse_delta <= 0:
        return 0.0
    if metric == "R²":
        scale = max(abs(reference_value), 1.0)
    else:
        scale = max(abs(reference_value), 1e-12)
    return float(adverse_delta / scale)


def compare_model_performance(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    target_column: str,
    prediction_column: str,
    probability_column: str | None = None,
    task_type: TaskType = "auto",
) -> pd.DataFrame:
    """Compare reference and current model performance metric by metric.

    Returns a DataFrame with normalized deltas, degradation direction, and
    Low/Medium/High severity values suitable for scoring and display.
    """

    if task_type not in {"auto", "classification", "regression"}:
        raise ValueError("task_type must be 'auto', 'classification', or 'regression'.")
    if target_column == prediction_column:
        raise ValueError("Target and prediction columns must be different.")
    if probability_column == target_column:
        raise ValueError("Target and probability columns must be different.")
    _validate_columns(
        reference, target_column, prediction_column, probability_column, "Reference"
    )
    _validate_columns(current, target_column, prediction_column, probability_column, "Current")

    reference_target, reference_prediction, reference_probability = _aligned_values(
        reference, target_column, prediction_column, probability_column
    )
    current_target, current_prediction, current_probability = _aligned_values(
        current, target_column, prediction_column, probability_column
    )
    resolved_task = infer_task_type(reference_target) if task_type == "auto" else task_type

    if resolved_task == "classification":
        reference_metrics = calculate_classification_metrics(
            reference_target, reference_prediction, reference_probability
        )
        current_metrics = calculate_classification_metrics(
            current_target, current_prediction, current_probability
        )
    else:
        if probability_column is not None:
            raise ValueError("A probability column is only supported for classification.")
        reference_metrics = calculate_regression_metrics(reference_target, reference_prediction)
        current_metrics = calculate_regression_metrics(current_target, current_prediction)

    rows: list[dict[str, object]] = []
    for metric in reference_metrics:
        if metric not in current_metrics:
            continue
        reference_value = reference_metrics[metric]
        current_value = current_metrics[metric]
        delta = current_value - reference_value
        degradation = _degradation_fraction(metric, reference_value, current_value)
        rows.append(
            {
                "metric": metric,
                "reference_value": reference_value,
                "current_value": current_value,
                "delta": delta,
                "change_percent": degradation * 100.0,
                "is_degradation": degradation > 0.0,
                "severity": _metric_severity(degradation),
                "task_type": resolved_task,
            }
        )
    return pd.DataFrame(rows)
