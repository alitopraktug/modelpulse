"""Tests for performance comparison and report generation."""

from datetime import UTC, datetime

import pandas as pd

from performance_monitor import compare_model_performance, infer_task_type
from report_generator import generate_csv_report, generate_text_report
from schema_validator import validate_schema
from scoring import calculate_system_health_score


def test_infer_task_type_supports_classification_and_regression() -> None:
    assert infer_task_type(pd.Series([0, 1, 0, 1])) == "classification"
    assert infer_task_type(pd.Series([0.1, 1.7, 3.2, 4.8])) == "regression"


def test_classification_comparison_detects_degradation() -> None:
    reference = pd.DataFrame(
        {"actual": [0, 0, 1, 1], "prediction": [0, 0, 1, 1], "probability": [0.1, 0.2, 0.8, 0.9]}
    )
    current = pd.DataFrame(
        {"actual": [0, 0, 1, 1], "prediction": [1, 1, 0, 0], "probability": [0.8, 0.7, 0.3, 0.2]}
    )
    result = compare_model_performance(
        reference,
        current,
        target_column="actual",
        prediction_column="prediction",
        probability_column="probability",
        task_type="classification",
    )
    assert set(result["severity"]) == {"High"}
    assert result["is_degradation"].all()


def test_regression_comparison_uses_error_direction() -> None:
    reference = pd.DataFrame({"actual": [1.0, 2.0, 3.0], "prediction": [1.0, 2.0, 3.0]})
    current = pd.DataFrame({"actual": [1.0, 2.0, 3.0], "prediction": [4.0, 5.0, 6.0]})
    result = compare_model_performance(
        reference,
        current,
        target_column="actual",
        prediction_column="prediction",
        task_type="regression",
    )
    assert result.loc[result["metric"] == "RMSE", "is_degradation"].item()


def test_csv_and_text_reports_include_all_sections() -> None:
    reference = pd.DataFrame({"feature": [1, 2, 3]})
    current = pd.DataFrame({"feature": [1, 2, 3]})
    drift = pd.DataFrame(
        [
            {
                "feature": "feature",
                "feature_type": "numerical",
                "severity": "Low",
                "reference_missing_rate": 0.0,
                "current_missing_rate": 0.0,
                "missing_value_shift": 0.0,
                "psi": 0.0,
                "ks_statistic": 0.0,
                "ks_p_value": 1.0,
                "js_divergence": None,
            }
        ]
    )
    schema = validate_schema(reference, current)
    health = calculate_system_health_score(drift, schema_report=schema)
    csv_report = generate_csv_report(drift, schema, health)
    text_report = generate_text_report(
        drift,
        schema,
        health,
        generated_at=datetime(2026, 8, 1, tzinfo=UTC),
    )
    assert "System Health" in csv_report
    assert "Feature Drift" in csv_report
    assert "MODELPULSE MONITORING REPORT" in text_report
    assert "2026-08-01" in text_report
