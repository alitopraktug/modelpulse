"""Statistical drift detection utilities for ModelPulse.

The module intentionally contains no user-interface code.  Every public
function accepts pandas objects and returns plain values or data frames so it
can be reused from tests, notebooks, batch jobs, and the Streamlit app.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

Severity = Literal["Low", "Medium", "High"]

_SEVERITY_RANK: dict[Severity, int] = {"Low": 0, "Medium": 1, "High": 2}


@dataclass(frozen=True)
class FeatureDriftResult:
    """A normalized drift result for one feature."""

    feature: str
    feature_type: str
    severity: Severity
    reference_missing_rate: float
    current_missing_rate: float
    missing_value_shift: float
    psi: float | None = None
    ks_statistic: float | None = None
    ks_p_value: float | None = None
    js_divergence: float | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly dictionary."""

        return asdict(self)


def _validate_series_pair(reference: pd.Series, current: pd.Series) -> None:
    """Validate inputs shared by all feature-level metrics."""

    if not isinstance(reference, pd.Series) or not isinstance(current, pd.Series):
        raise TypeError("Reference and current values must be pandas Series objects.")
    if reference.empty or current.empty:
        raise ValueError("Reference and current series must each contain at least one row.")


def _finite_numeric_values(series: pd.Series, label: str) -> np.ndarray:
    """Convert a series to a finite float array with a clear failure message."""

    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = numeric[np.isfinite(numeric)]
    if finite.size == 0:
        raise ValueError(f"{label} series has no finite numerical values to analyze.")
    return finite


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate Population Stability Index for a numerical feature.

    Quantile boundaries are learned only from the reference distribution and
    then applied to both samples. This avoids allowing the current sample to
    redefine the baseline.

    Args:
        reference: Baseline numerical observations.
        current: Current numerical observations.
        bins: Maximum number of quantile bins. Must be at least two.
        epsilon: Smoothing value used for empty bins.

    Returns:
        A non-negative PSI value.

    Raises:
        TypeError: If inputs are not pandas Series.
        ValueError: If configuration or numerical observations are invalid.
    """

    _validate_series_pair(reference, current)
    if bins < 2:
        raise ValueError("PSI requires at least two bins.")
    if epsilon <= 0:
        raise ValueError("PSI epsilon must be greater than zero.")

    reference_values = _finite_numeric_values(reference, "Reference")
    current_values = _finite_numeric_values(current, "Current")

    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    internal_edges = np.unique(np.quantile(reference_values, quantiles))
    edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))

    reference_counts, _ = np.histogram(reference_values, bins=edges)
    current_counts, _ = np.histogram(current_values, bins=edges)
    bin_count = len(reference_counts)

    reference_ratio = (reference_counts + epsilon) / (
        reference_counts.sum() + epsilon * bin_count
    )
    current_ratio = (current_counts + epsilon) / (
        current_counts.sum() + epsilon * bin_count
    )
    psi = np.sum((current_ratio - reference_ratio) * np.log(current_ratio / reference_ratio))
    return float(max(0.0, psi))


def calculate_ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Run a two-sample Kolmogorov-Smirnov test on finite numerical values.

    Returns:
        A tuple containing the KS statistic and p-value.
    """

    _validate_series_pair(reference, current)
    reference_values = _finite_numeric_values(reference, "Reference")
    current_values = _finite_numeric_values(current, "Current")
    result = ks_2samp(reference_values, current_values, alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def calculate_categorical_js_divergence(
    reference: pd.Series,
    current: pd.Series,
) -> float:
    """Calculate base-2 Jensen-Shannon divergence for a categorical feature.

    Missing values are excluded because their change is measured independently
    by :func:`calculate_missing_value_shift`. The result is in the [0, 1]
    interval.
    """

    _validate_series_pair(reference, current)
    reference_clean = reference.dropna().astype(str)
    current_clean = current.dropna().astype(str)

    if reference_clean.empty and current_clean.empty:
        return 0.0
    if reference_clean.empty or current_clean.empty:
        return 1.0

    categories = reference_clean.unique().tolist()
    categories.extend(value for value in current_clean.unique() if value not in categories)
    reference_probabilities = (
        reference_clean.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    )
    current_probabilities = (
        current_clean.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    )
    divergence = jensenshannon(
        reference_probabilities,
        current_probabilities,
        base=2.0,
    ) ** 2
    return float(np.clip(divergence, 0.0, 1.0))


def calculate_missing_value_shift(reference: pd.Series, current: pd.Series) -> float:
    """Return the absolute change in missing-value rate as a fraction."""

    _validate_series_pair(reference, current)
    return float(abs(current.isna().mean() - reference.isna().mean()))


def _severity_for_psi(psi: float | None) -> Severity:
    if psi is None or np.isnan(psi):
        return "Low"
    if psi >= 0.25:
        return "High"
    if psi >= 0.10:
        return "Medium"
    return "Low"


def _severity_for_ks(statistic: float | None, p_value: float | None) -> Severity:
    if statistic is None or p_value is None or np.isnan(statistic) or np.isnan(p_value):
        return "Low"
    if p_value < 0.01 and statistic >= 0.20:
        return "High"
    if p_value < 0.05 and statistic >= 0.10:
        return "Medium"
    return "Low"


def _severity_for_js(divergence: float | None) -> Severity:
    if divergence is None or np.isnan(divergence):
        return "Low"
    if divergence >= 0.15:
        return "High"
    if divergence >= 0.05:
        return "Medium"
    return "Low"


def _severity_for_missing_shift(shift: float) -> Severity:
    if shift >= 0.15:
        return "High"
    if shift >= 0.05:
        return "Medium"
    return "Low"


def _maximum_severity(*severities: Severity) -> Severity:
    """Return the most serious severity from one or more values."""

    return max(severities, key=_SEVERITY_RANK.__getitem__)


def analyze_numerical_feature(
    feature: str,
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> FeatureDriftResult:
    """Analyze PSI, KS, and missing-value shift for a numerical feature."""

    _validate_series_pair(reference, current)
    missing_shift = calculate_missing_value_shift(reference, current)
    try:
        psi = calculate_psi(reference, current, bins=bins)
        ks_statistic, ks_p_value = calculate_ks_test(reference, current)
        metric_severity = _maximum_severity(
            _severity_for_psi(psi),
            _severity_for_ks(ks_statistic, ks_p_value),
            _severity_for_missing_shift(missing_shift),
        )
        message = "Numerical distribution analyzed successfully."
    except ValueError as exc:
        psi = None
        ks_statistic = None
        ks_p_value = None
        metric_severity = _maximum_severity(
            "High" if missing_shift > 0 else "Medium",
            _severity_for_missing_shift(missing_shift),
        )
        message = str(exc)

    return FeatureDriftResult(
        feature=feature,
        feature_type="numerical",
        severity=metric_severity,
        reference_missing_rate=float(reference.isna().mean()),
        current_missing_rate=float(current.isna().mean()),
        missing_value_shift=missing_shift,
        psi=psi,
        ks_statistic=ks_statistic,
        ks_p_value=ks_p_value,
        message=message,
    )


def analyze_categorical_feature(
    feature: str,
    reference: pd.Series,
    current: pd.Series,
) -> FeatureDriftResult:
    """Analyze Jensen-Shannon divergence and missing shift for a category."""

    _validate_series_pair(reference, current)
    missing_shift = calculate_missing_value_shift(reference, current)
    divergence = calculate_categorical_js_divergence(reference, current)
    severity = _maximum_severity(
        _severity_for_js(divergence),
        _severity_for_missing_shift(missing_shift),
    )
    return FeatureDriftResult(
        feature=feature,
        feature_type="categorical",
        severity=severity,
        reference_missing_rate=float(reference.isna().mean()),
        current_missing_rate=float(current.isna().mean()),
        missing_value_shift=missing_shift,
        js_divergence=divergence,
        message="Categorical distribution analyzed successfully.",
    )


def _logical_type(series: pd.Series) -> str:
    """Return the drift-relevant logical type for a pandas Series."""

    if pd.api.types.is_bool_dtype(series.dtype):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "numerical"
    return "categorical"


def _validate_dataframes(reference: pd.DataFrame, current: pd.DataFrame) -> None:
    if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise TypeError("Reference and current datasets must be pandas DataFrame objects.")
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets must each contain at least one row.")
    if reference.columns.has_duplicates or current.columns.has_duplicates:
        raise ValueError("Datasets must not contain duplicate column names.")
    if not all(isinstance(column, str) for column in reference.columns):
        raise ValueError("Reference dataset column names must all be strings.")
    if not all(isinstance(column, str) for column in current.columns):
        raise ValueError("Current dataset column names must all be strings.")


def analyze_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    exclude_columns: list[str] | tuple[str, ...] | None = None,
    bins: int = 10,
) -> pd.DataFrame:
    """Analyze feature drift across two data frames.

    Missing, added, and type-incompatible columns are retained in the result as
    high-severity rows so downstream scoring cannot silently ignore them.

    Args:
        reference: Baseline dataset.
        current: Dataset to compare with the baseline.
        exclude_columns: Optional columns such as targets or predictions that
            should not contribute to feature drift.
        bins: Maximum numerical PSI bin count.

    Returns:
        One row per included feature with normalized metric columns.
    """

    _validate_dataframes(reference, current)
    excluded = set(exclude_columns or [])
    ordered_columns = [column for column in reference.columns if column not in excluded]
    ordered_columns.extend(
        column for column in current.columns if column not in reference.columns and column not in excluded
    )

    results: list[FeatureDriftResult] = []
    for feature in ordered_columns:
        if feature not in current.columns:
            results.append(
                FeatureDriftResult(
                    feature=feature,
                    feature_type="missing_column",
                    severity="High",
                    reference_missing_rate=float(reference[feature].isna().mean()),
                    current_missing_rate=1.0,
                    missing_value_shift=float(1.0 - reference[feature].isna().mean()),
                    message="Feature is missing from the current dataset.",
                )
            )
            continue
        if feature not in reference.columns:
            results.append(
                FeatureDriftResult(
                    feature=feature,
                    feature_type="new_column",
                    severity="High",
                    reference_missing_rate=1.0,
                    current_missing_rate=float(current[feature].isna().mean()),
                    missing_value_shift=float(1.0 - current[feature].isna().mean()),
                    message="Feature is new in the current dataset.",
                )
            )
            continue

        reference_type = _logical_type(reference[feature])
        current_type = _logical_type(current[feature])
        if reference_type != current_type:
            results.append(
                FeatureDriftResult(
                    feature=feature,
                    feature_type="type_mismatch",
                    severity="High",
                    reference_missing_rate=float(reference[feature].isna().mean()),
                    current_missing_rate=float(current[feature].isna().mean()),
                    missing_value_shift=calculate_missing_value_shift(
                        reference[feature], current[feature]
                    ),
                    message=(
                        f"Feature type changed from {reference[feature].dtype} "
                        f"to {current[feature].dtype}."
                    ),
                )
            )
        elif reference_type == "numerical":
            results.append(
                analyze_numerical_feature(feature, reference[feature], current[feature], bins=bins)
            )
        else:
            results.append(analyze_categorical_feature(feature, reference[feature], current[feature]))

    columns = list(FeatureDriftResult.__dataclass_fields__)
    return pd.DataFrame([result.to_dict() for result in results], columns=columns)
