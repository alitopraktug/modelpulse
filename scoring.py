"""Transparent system-health scoring for ModelPulse analysis results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from schema_validator import SchemaValidationReport

_SEVERITY_RISK = {"Low": 0.10, "Medium": 0.50, "High": 1.00}
_SCHEMA_PENALTY = {"Low": 0.25, "Medium": 1.00, "High": 2.00}


@dataclass(frozen=True)
class HealthScoreResult:
    """Overall health score and its inspectable component scores."""

    score: float
    status: str
    drift_health: float
    schema_health: float | None
    performance_health: float | None
    analyzed_feature_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly dictionary."""

        return asdict(self)


def _normalize_records(
    records: pd.DataFrame | Sequence[Mapping[str, Any]],
    label: str,
) -> list[dict[str, Any]]:
    if isinstance(records, pd.DataFrame):
        return records.to_dict(orient="records")
    if isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        return [dict(record) for record in records]
    raise TypeError(f"{label} results must be a pandas DataFrame or a sequence of mappings.")


def _risk_for_severity(value: Any) -> float:
    severity = str(value)
    if severity not in _SEVERITY_RISK:
        raise ValueError(
            f"Unknown severity '{severity}'. Expected one of: Low, Medium, High."
        )
    return _SEVERITY_RISK[severity]


def calculate_feature_risk_scores(
    drift_results: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Convert per-feature severities into risk scores from 0 to 100."""

    records = _normalize_records(drift_results, "Drift")
    output: list[dict[str, Any]] = []
    for record in records:
        if "feature" not in record or "severity" not in record:
            raise ValueError("Each drift result must contain 'feature' and 'severity' fields.")
        output.append(
            {
                "feature": str(record["feature"]),
                "severity": str(record["severity"]),
                "risk_score": round(_risk_for_severity(record["severity"]) * 100.0, 1),
            }
        )
    return pd.DataFrame(output, columns=["feature", "severity", "risk_score"])


def _drift_health(records: list[dict[str, Any]]) -> float:
    if not records:
        return 100.0
    risks = [_risk_for_severity(record.get("severity")) for record in records]
    return float(np.clip(100.0 * (1.0 - np.mean(risks)), 0.0, 100.0))


def _schema_health(report: SchemaValidationReport) -> float:
    denominator = max(report.checked_column_count, 1)
    total_penalty = sum(_SCHEMA_PENALTY[issue.severity] for issue in report.issues)
    return float(np.clip(100.0 * (1.0 - total_penalty / denominator), 0.0, 100.0))


def _performance_health(records: list[dict[str, Any]]) -> float:
    degradations = [
        record
        for record in records
        if bool(record.get("is_degradation", True)) and "severity" in record
    ]
    if not degradations:
        return 100.0
    risks = [_risk_for_severity(record["severity"]) for record in degradations]
    return float(np.clip(100.0 * (1.0 - np.mean(risks)), 0.0, 100.0))


def _status_for_score(score: float) -> str:
    if score >= 85.0:
        return "Healthy"
    if score >= 70.0:
        return "Monitor"
    if score >= 50.0:
        return "Degraded"
    return "Critical"


def calculate_system_health_score(
    drift_results: pd.DataFrame | Sequence[Mapping[str, Any]],
    schema_report: SchemaValidationReport | None = None,
    performance_results: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
) -> HealthScoreResult:
    """Calculate a bounded and explainable system health score.

    Available components are weighted as drift 60%, schema 25%, and model
    performance 15%. Missing optional components are removed and the remaining
    weights are normalized, so unavailable model labels do not create a penalty.
    A high-severity schema issue caps the final status at ``Degraded``.
    """

    drift_records = _normalize_records(drift_results, "Drift")
    for record in drift_records:
        if "severity" not in record:
            raise ValueError("Each drift result must contain a 'severity' field.")

    components: list[tuple[float, float]] = []
    drift_health = _drift_health(drift_records)
    components.append((drift_health, 0.60))

    schema_health: float | None = None
    if schema_report is not None:
        if not isinstance(schema_report, SchemaValidationReport):
            raise TypeError("schema_report must be a SchemaValidationReport instance.")
        schema_health = _schema_health(schema_report)
        components.append((schema_health, 0.25))

    performance_health: float | None = None
    if performance_results is not None:
        performance_records = _normalize_records(performance_results, "Performance")
        performance_health = _performance_health(performance_records)
        components.append((performance_health, 0.15))

    weight_total = sum(weight for _, weight in components)
    score = sum(value * weight for value, weight in components) / weight_total
    score = round(float(np.clip(score, 0.0, 100.0)), 1)
    status = _status_for_score(score)
    if schema_report is not None and schema_report.high_issue_count > 0 and score >= 70.0:
        status = "Degraded"

    return HealthScoreResult(
        score=score,
        status=status,
        drift_health=round(drift_health, 1),
        schema_health=None if schema_health is None else round(schema_health, 1),
        performance_health=(
            None if performance_health is None else round(performance_health, 1)
        ),
        analyzed_feature_count=len(drift_records),
    )
