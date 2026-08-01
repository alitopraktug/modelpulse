"""Tests for health scoring."""

import pandas as pd
import pytest

from schema_validator import SchemaIssue, SchemaValidationReport
from scoring import calculate_feature_risk_scores, calculate_system_health_score


def test_all_low_drift_produces_healthy_score() -> None:
    drift = pd.DataFrame(
        [
            {"feature": "age", "severity": "Low"},
            {"feature": "income", "severity": "Low"},
        ]
    )
    result = calculate_system_health_score(drift)
    assert result.score == pytest.approx(90.0)
    assert result.status == "Healthy"


def test_all_high_drift_produces_critical_score() -> None:
    drift = pd.DataFrame(
        [
            {"feature": "age", "severity": "High"},
            {"feature": "income", "severity": "High"},
        ]
    )
    result = calculate_system_health_score(drift)
    assert result.score == pytest.approx(0.0)
    assert result.status == "Critical"


def test_score_is_bounded_between_zero_and_one_hundred() -> None:
    for severity in ["Low", "Medium", "High"]:
        result = calculate_system_health_score([{"feature": "x", "severity": severity}])
        assert 0.0 <= result.score <= 100.0


def test_schema_issue_reduces_score_and_caps_status() -> None:
    drift = pd.DataFrame([{"feature": "age", "severity": "Low"}])
    schema_report = SchemaValidationReport(
        reference_column_count=10,
        current_column_count=9,
        checked_column_count=10,
        issues=(
            SchemaIssue(
                code="MISSING_COLUMN",
                column="income",
                severity="High",
                message="Column is missing.",
            ),
        ),
    )
    result = calculate_system_health_score(drift, schema_report=schema_report)
    assert result.score < 90.0
    assert result.status == "Degraded"


def test_performance_degradation_contributes_to_score() -> None:
    drift = pd.DataFrame([{"feature": "age", "severity": "Low"}])
    performance = pd.DataFrame(
        [{"metric": "f1", "severity": "High", "is_degradation": True}]
    )
    result = calculate_system_health_score(drift, performance_results=performance)
    assert result.performance_health == pytest.approx(0.0)
    assert result.score < result.drift_health


def test_feature_risk_scores_have_expected_mapping() -> None:
    output = calculate_feature_risk_scores(
        [
            {"feature": "a", "severity": "Low"},
            {"feature": "b", "severity": "Medium"},
            {"feature": "c", "severity": "High"},
        ]
    )
    assert output["risk_score"].tolist() == [10.0, 50.0, 100.0]


def test_unknown_severity_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown severity"):
        calculate_system_health_score([{"feature": "x", "severity": "Critical"}])
