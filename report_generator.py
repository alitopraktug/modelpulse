"""Downloadable report generation for ModelPulse."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import pandas as pd

from schema_validator import SchemaValidationReport
from scoring import HealthScoreResult


def generate_recommendations(
    drift_results: pd.DataFrame,
    schema_report: SchemaValidationReport,
    performance_results: pd.DataFrame | None = None,
) -> list[str]:
    """Create concise, deterministic recommendations from analysis results."""

    recommendations: list[str] = []
    high_drift = drift_results.loc[drift_results["severity"] == "High", "feature"].tolist()
    medium_drift = drift_results.loc[drift_results["severity"] == "Medium", "feature"].tolist()
    if high_drift:
        names = ", ".join(str(name) for name in high_drift[:5])
        recommendations.append(
            f"Investigate the upstream sources and transformation logic for high-risk features: {names}."
        )
    if medium_drift:
        names = ", ".join(str(name) for name in medium_drift[:5])
        recommendations.append(f"Increase monitoring frequency for medium-risk features: {names}.")

    missing_columns = [
        issue.column for issue in schema_report.issues if issue.code == "MISSING_COLUMN"
    ]
    if missing_columns:
        recommendations.append(
            "Restore or explicitly retire missing production columns before the next model run: "
            + ", ".join(str(column) for column in missing_columns)
            + "."
        )
    type_changes = [
        issue.column
        for issue in schema_report.issues
        if issue.code in {"INCOMPATIBLE_DATA_TYPE", "DATA_TYPE_CHANGE"}
    ]
    if type_changes:
        recommendations.append(
            "Validate serialization and feature casting for columns with type changes: "
            + ", ".join(str(column) for column in type_changes)
            + "."
        )

    if performance_results is not None and not performance_results.empty:
        degraded = performance_results[
            performance_results["is_degradation"] & performance_results["severity"].isin(["Medium", "High"])
        ]
        if not degraded.empty:
            recommendations.append(
                "Review model thresholds or retraining readiness; material degradation was detected in: "
                + ", ".join(degraded["metric"].astype(str).tolist())
                + "."
            )

    if not recommendations:
        recommendations.append(
            "No material intervention is required. Continue monitoring on the current schedule."
        )
    return recommendations


def _format_number(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (float, int)):
        return f"{float(value):.6f}"
    return str(value)


def build_report_dataframe(
    drift_results: pd.DataFrame,
    schema_report: SchemaValidationReport,
    health_score: HealthScoreResult,
    performance_results: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a sectioned, rectangular report suitable for CSV export."""

    rows: list[dict[str, str]] = [
        {
            "section": "System Health",
            "item": "Overall",
            "severity": health_score.status,
            "reference_value": "",
            "current_value": _format_number(health_score.score),
            "delta": "",
            "details": json.dumps(health_score.to_dict(), sort_keys=True),
        }
    ]
    for record in drift_results.to_dict(orient="records"):
        metrics = {
            key: record.get(key)
            for key in ("psi", "ks_statistic", "ks_p_value", "js_divergence")
            if record.get(key) is not None and not pd.isna(record.get(key))
        }
        rows.append(
            {
                "section": "Feature Drift",
                "item": str(record.get("feature", "")),
                "severity": str(record.get("severity", "")),
                "reference_value": _format_number(record.get("reference_missing_rate")),
                "current_value": _format_number(record.get("current_missing_rate")),
                "delta": _format_number(record.get("missing_value_shift")),
                "details": json.dumps(metrics, sort_keys=True),
            }
        )
    for issue in schema_report.issues:
        rows.append(
            {
                "section": "Schema Validation",
                "item": issue.column or "Dataset",
                "severity": issue.severity,
                "reference_value": issue.reference_type or "",
                "current_value": issue.current_type or "",
                "delta": issue.code,
                "details": issue.message,
            }
        )
    if performance_results is not None:
        for record in performance_results.to_dict(orient="records"):
            rows.append(
                {
                    "section": "Model Performance",
                    "item": str(record.get("metric", "")),
                    "severity": str(record.get("severity", "")),
                    "reference_value": _format_number(record.get("reference_value")),
                    "current_value": _format_number(record.get("current_value")),
                    "delta": _format_number(record.get("delta")),
                    "details": (
                        f"Degradation: {_format_number(record.get('change_percent'))}%"
                    ),
                }
            )
    return pd.DataFrame(rows)


def generate_csv_report(
    drift_results: pd.DataFrame,
    schema_report: SchemaValidationReport,
    health_score: HealthScoreResult,
    performance_results: pd.DataFrame | None = None,
) -> str:
    """Return the complete analysis report as UTF-8 CSV text."""

    return build_report_dataframe(
        drift_results, schema_report, health_score, performance_results
    ).to_csv(index=False)


def generate_text_report(
    drift_results: pd.DataFrame,
    schema_report: SchemaValidationReport,
    health_score: HealthScoreResult,
    performance_results: pd.DataFrame | None = None,
    *,
    generated_at: datetime | None = None,
) -> str:
    """Return a concise plain-text executive report."""

    timestamp = generated_at or datetime.now(UTC)
    severity_counts = drift_results["severity"].value_counts().to_dict()
    recommendations = generate_recommendations(
        drift_results, schema_report, performance_results
    )
    lines: list[str] = [
        "MODELPULSE MONITORING REPORT",
        "=" * 32,
        f"Generated: {timestamp.astimezone(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"System health: {health_score.score:.1f}/100 ({health_score.status})",
        "",
        "COMPONENT HEALTH",
        f"Drift: {health_score.drift_health:.1f}/100",
        f"Schema: {_format_number(health_score.schema_health) or 'Not available'}/100",
        f"Performance: {_format_number(health_score.performance_health) or 'Not available'}/100",
        "",
        "FEATURE DRIFT",
        f"Analyzed features: {len(drift_results)}",
        f"High: {severity_counts.get('High', 0)}",
        f"Medium: {severity_counts.get('Medium', 0)}",
        f"Low: {severity_counts.get('Low', 0)}",
        "",
        "SCHEMA VALIDATION",
        f"Status: {'Compatible' if schema_report.is_valid else 'Action required'}",
        f"Issues: {len(schema_report.issues)}",
    ]
    if performance_results is not None and not performance_results.empty:
        lines.extend(["", "MODEL PERFORMANCE"])
        for record in performance_results.to_dict(orient="records"):
            lines.append(
                f"{record['metric']}: {record['reference_value']:.4f} -> "
                f"{record['current_value']:.4f} ({record['severity']})"
            )
    lines.extend(["", "RECOMMENDATIONS"])
    lines.extend(f"{index}. {item}" for index, item in enumerate(recommendations, start=1))
    return "\n".join(lines) + "\n"
