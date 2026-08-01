"""Schema comparison utilities for ModelPulse datasets."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Literal

import pandas as pd

SchemaSeverity = Literal["Low", "Medium", "High"]


@dataclass(frozen=True)
class SchemaIssue:
    """One actionable difference between reference and current schemas."""

    code: str
    column: str | None
    severity: SchemaSeverity
    message: str
    reference_type: str | None = None
    current_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly dictionary."""

        return asdict(self)


@dataclass(frozen=True)
class SchemaValidationReport:
    """Complete result of comparing two DataFrame schemas."""

    reference_column_count: int
    current_column_count: int
    checked_column_count: int
    issues: tuple[SchemaIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Return whether the schema has no high-severity incompatibility."""

        return not any(issue.severity == "High" for issue in self.issues)

    @property
    def high_issue_count(self) -> int:
        """Return the number of high-severity issues."""

        return sum(issue.severity == "High" for issue in self.issues)

    def to_dataframe(self) -> pd.DataFrame:
        """Return issues as a stable, display-ready DataFrame."""

        columns = list(SchemaIssue.__dataclass_fields__)
        return pd.DataFrame([issue.to_dict() for issue in self.issues], columns=columns)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible report representation."""

        return {
            "is_valid": self.is_valid,
            "reference_column_count": self.reference_column_count,
            "current_column_count": self.current_column_count,
            "checked_column_count": self.checked_column_count,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def infer_logical_type(series: pd.Series) -> str:
    """Map a pandas dtype to a stable logical schema type."""

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if isinstance(dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
        return "categorical"
    return "unsupported"


def _duplicate_names(columns: pd.Index) -> list[str]:
    counts = Counter(str(column) for column in columns)
    return sorted(name for name, count in counts.items() if count > 1)


def _validate_inputs(reference: pd.DataFrame, current: pd.DataFrame) -> None:
    if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise TypeError("Reference and current datasets must be pandas DataFrame objects.")
    if len(reference.columns) == 0 or len(current.columns) == 0:
        raise ValueError("Reference and current datasets must each contain at least one column.")
    if not all(isinstance(column, str) for column in reference.columns):
        raise ValueError("Reference dataset column names must all be strings.")
    if not all(isinstance(column, str) for column in current.columns):
        raise ValueError("Current dataset column names must all be strings.")


def validate_schema(reference: pd.DataFrame, current: pd.DataFrame) -> SchemaValidationReport:
    """Compare column presence, order, and data types between two datasets.

    Severity rules are deliberately explicit: missing columns and incompatible
    logical types are high risk, new columns and compatible dtype changes are
    medium risk, and column order changes are low risk.
    """

    _validate_inputs(reference, current)
    issues: list[SchemaIssue] = []

    reference_duplicates = _duplicate_names(reference.columns)
    current_duplicates = _duplicate_names(current.columns)
    for column in reference_duplicates:
        issues.append(
            SchemaIssue(
                code="DUPLICATE_REFERENCE_COLUMN",
                column=column,
                severity="High",
                message=f"Reference dataset contains duplicate column '{column}'.",
            )
        )
    for column in current_duplicates:
        issues.append(
            SchemaIssue(
                code="DUPLICATE_CURRENT_COLUMN",
                column=column,
                severity="High",
                message=f"Current dataset contains duplicate column '{column}'.",
            )
        )

    reference_columns = list(dict.fromkeys(str(column) for column in reference.columns))
    current_columns = list(dict.fromkeys(str(column) for column in current.columns))
    reference_set = set(reference_columns)
    current_set = set(current_columns)

    for column in reference_columns:
        if column not in current_set:
            issues.append(
                SchemaIssue(
                    code="MISSING_COLUMN",
                    column=column,
                    severity="High",
                    message=f"Expected column '{column}' is missing from the current dataset.",
                    reference_type=str(reference[column].dtype),
                )
            )

    for column in current_columns:
        if column not in reference_set:
            issues.append(
                SchemaIssue(
                    code="NEW_COLUMN",
                    column=column,
                    severity="Medium",
                    message=f"Current dataset contains new column '{column}'.",
                    current_type=str(current[column].dtype),
                )
            )

    common_columns = [column for column in reference_columns if column in current_set]
    if not reference_duplicates and not current_duplicates:
        for column in common_columns:
            reference_dtype = str(reference[column].dtype)
            current_dtype = str(current[column].dtype)
            reference_logical = infer_logical_type(reference[column])
            current_logical = infer_logical_type(current[column])
            if reference_logical != current_logical:
                issues.append(
                    SchemaIssue(
                        code="INCOMPATIBLE_DATA_TYPE",
                        column=column,
                        severity="High",
                        message=(
                            f"Column '{column}' changed from logical type "
                            f"'{reference_logical}' to '{current_logical}'."
                        ),
                        reference_type=reference_dtype,
                        current_type=current_dtype,
                    )
                )
            elif reference_dtype != current_dtype:
                issues.append(
                    SchemaIssue(
                        code="DATA_TYPE_CHANGE",
                        column=column,
                        severity="Medium",
                        message=(
                            f"Column '{column}' changed dtype from "
                            f"'{reference_dtype}' to '{current_dtype}'."
                        ),
                        reference_type=reference_dtype,
                        current_type=current_dtype,
                    )
                )

    current_common_order = [column for column in current_columns if column in reference_set]
    if common_columns != current_common_order:
        issues.append(
            SchemaIssue(
                code="COLUMN_ORDER_CHANGE",
                column=None,
                severity="Low",
                message="The relative order of shared columns changed.",
            )
        )

    return SchemaValidationReport(
        reference_column_count=len(reference.columns),
        current_column_count=len(current.columns),
        checked_column_count=len(set(reference_columns) | set(current_columns)),
        issues=tuple(issues),
    )
