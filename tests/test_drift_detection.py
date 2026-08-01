"""Tests for statistical drift detection."""

import numpy as np
import pandas as pd
import pytest

from drift_detection import (
    analyze_drift,
    calculate_categorical_js_divergence,
    calculate_ks_test,
    calculate_missing_value_shift,
    calculate_psi,
)
from schema_validator import validate_schema


def test_psi_is_zero_for_identical_data() -> None:
    values = pd.Series(np.arange(1, 101, dtype=float))
    assert calculate_psi(values, values.copy()) == pytest.approx(0.0, abs=1e-12)


def test_psi_detects_large_numerical_shift() -> None:
    rng = np.random.default_rng(7)
    reference = pd.Series(rng.normal(0.0, 1.0, 2_000))
    current = pd.Series(rng.normal(2.0, 1.0, 2_000))
    assert calculate_psi(reference, current) >= 0.25


def test_ks_test_detects_different_distributions() -> None:
    rng = np.random.default_rng(11)
    statistic, p_value = calculate_ks_test(
        pd.Series(rng.normal(0.0, 1.0, 1_000)),
        pd.Series(rng.normal(1.0, 1.0, 1_000)),
    )
    assert statistic > 0.20
    assert p_value < 0.01


def test_categorical_js_divergence_boundaries() -> None:
    identical = pd.Series(["A", "A", "B", "B"])
    disjoint = pd.Series(["C", "C", "D", "D"])
    assert calculate_categorical_js_divergence(identical, identical) == pytest.approx(0.0)
    assert calculate_categorical_js_divergence(identical, disjoint) == pytest.approx(1.0)


def test_missing_value_shift_uses_absolute_rate_difference() -> None:
    reference = pd.Series([1.0, 2.0, np.nan, 4.0])
    current = pd.Series([1.0, np.nan, np.nan, np.nan])
    assert calculate_missing_value_shift(reference, current) == pytest.approx(0.50)


def test_analyze_drift_returns_severity_for_every_feature() -> None:
    rng = np.random.default_rng(19)
    reference = pd.DataFrame(
        {
            "stable": rng.normal(0, 1, 800),
            "shifted": rng.normal(0, 1, 800),
            "category": rng.choice(["A", "B"], 800, p=[0.5, 0.5]),
        }
    )
    current = pd.DataFrame(
        {
            "stable": reference["stable"].copy(),
            "shifted": rng.normal(3, 1, 800),
            "category": rng.choice(["A", "B", "C"], 800, p=[0.1, 0.1, 0.8]),
        }
    )
    results = analyze_drift(reference, current)
    assert set(results["severity"]) <= {"Low", "Medium", "High"}
    assert len(results) == 3
    severities = results.set_index("feature")["severity"].to_dict()
    assert severities["stable"] == "Low"
    assert severities["shifted"] == "High"
    assert severities["category"] == "High"


def test_analyze_drift_marks_column_changes_as_high() -> None:
    reference = pd.DataFrame({"shared": [1, 2, 3], "removed": [4, 5, 6]})
    current = pd.DataFrame({"shared": [1, 2, 3], "added": [7, 8, 9]})
    results = analyze_drift(reference, current).set_index("feature")
    assert results.loc["removed", "severity"] == "High"
    assert results.loc["added", "severity"] == "High"


def test_schema_validator_detects_column_and_type_changes() -> None:
    reference = pd.DataFrame({"age": [21, 34], "region": ["N", "S"], "removed": [1, 2]})
    current = pd.DataFrame({"age": ["21", "34"], "region": ["N", "S"], "added": [1, 2]})
    report = validate_schema(reference, current)
    issue_codes = {issue.code for issue in report.issues}
    assert {"MISSING_COLUMN", "NEW_COLUMN", "INCOMPATIBLE_DATA_TYPE"} <= issue_codes
    assert report.is_valid is False


def test_invalid_psi_configuration_has_clear_error() -> None:
    with pytest.raises(ValueError, match="at least two bins"):
        calculate_psi(pd.Series([1, 2]), pd.Series([1, 2]), bins=1)
