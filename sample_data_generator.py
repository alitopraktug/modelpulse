"""Deterministic sample datasets for demonstrating ModelPulse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _validate_generation_inputs(
    reference_rows: int,
    current_rows: int,
    random_state: int,
) -> None:
    if reference_rows < 100 or current_rows < 100:
        raise ValueError("Sample datasets must each contain at least 100 rows.")
    if reference_rows > 1_000_000 or current_rows > 1_000_000:
        raise ValueError("Sample datasets cannot exceed 1,000,000 rows each.")
    if not isinstance(random_state, int):
        raise TypeError("random_state must be an integer.")


def _make_predictions(
    rng: np.random.Generator,
    age: np.ndarray,
    income: np.ndarray,
    transactions: np.ndarray,
    noise_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits = -2.2 + 0.025 * (age - 40) + 0.000018 * (income - 55_000) + 0.08 * (
        transactions - 8
    )
    actual_probability = 1.0 / (1.0 + np.exp(-logits))
    actual = rng.binomial(1, actual_probability)
    predicted_logits = logits + rng.normal(0.0, noise_scale, size=len(age))
    predicted_probability = 1.0 / (1.0 + np.exp(-predicted_logits))
    predicted = (predicted_probability >= 0.5).astype(int)
    return actual, predicted_probability, predicted


def generate_sample_data(
    reference_rows: int = 1_200,
    current_rows: int = 1_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate reference and deliberately shifted current datasets.

    The current dataset includes numerical and categorical drift, a missing-rate
    increase, reduced prediction quality, one removed column, and one new
    column. The same arguments always produce identical output.
    """

    _validate_generation_inputs(reference_rows, current_rows, random_state)
    rng = np.random.default_rng(random_state)

    reference_age = np.clip(rng.normal(39.0, 11.0, reference_rows), 18, 80).round(0)
    reference_income = rng.lognormal(np.log(55_000), 0.38, reference_rows)
    reference_transactions = rng.poisson(8.0, reference_rows)
    reference_region = rng.choice(
        ["North", "South", "East", "West"], reference_rows, p=[0.29, 0.26, 0.24, 0.21]
    ).astype(object)
    reference_device = rng.choice(
        ["Desktop", "Mobile", "Tablet"], reference_rows, p=[0.42, 0.48, 0.10]
    )
    reference_plan = rng.choice(
        ["Basic", "Plus", "Premium"], reference_rows, p=[0.58, 0.30, 0.12]
    )
    reference_actual, reference_probability, reference_prediction = _make_predictions(
        rng,
        reference_age,
        reference_income,
        reference_transactions,
        noise_scale=0.35,
    )

    reference_missing = rng.choice(reference_rows, size=max(1, reference_rows // 50), replace=False)
    reference_region[reference_missing] = None
    reference = pd.DataFrame(
        {
            "age": reference_age.astype(int),
            "annual_income": reference_income.round(2),
            "monthly_transactions": reference_transactions,
            "region": reference_region,
            "device_type": reference_device,
            "subscription_plan": reference_plan,
            "legacy_score": rng.normal(620, 55, reference_rows).round(1),
            "actual_outcome": reference_actual,
            "predicted_outcome": reference_prediction,
            "predicted_probability": reference_probability.round(6),
        }
    )

    current_age = np.clip(rng.normal(46.0, 13.5, current_rows), 18, 85).round(0)
    current_income = rng.lognormal(np.log(64_000), 0.52, current_rows)
    current_transactions = rng.poisson(11.5, current_rows)
    current_region = rng.choice(
        ["North", "South", "East", "West", "Central"],
        current_rows,
        p=[0.18, 0.18, 0.17, 0.12, 0.35],
    ).astype(object)
    current_device = rng.choice(
        ["Desktop", "Mobile", "Tablet"], current_rows, p=[0.24, 0.68, 0.08]
    )
    current_plan = rng.choice(
        ["Basic", "Plus", "Premium", "Enterprise"],
        current_rows,
        p=[0.40, 0.32, 0.18, 0.10],
    )
    current_actual, current_probability, current_prediction = _make_predictions(
        rng,
        current_age,
        current_income,
        current_transactions,
        noise_scale=1.25,
    )
    current_missing = rng.choice(current_rows, size=max(1, current_rows // 5), replace=False)
    current_region[current_missing] = None
    current = pd.DataFrame(
        {
            "age": current_age.astype(int),
            "annual_income": current_income.round(2),
            "monthly_transactions": current_transactions,
            "region": current_region,
            "device_type": current_device,
            "subscription_plan": current_plan,
            "actual_outcome": current_actual,
            "predicted_outcome": current_prediction,
            "predicted_probability": current_probability.round(6),
            "engagement_band": rng.choice(
                ["Low", "Medium", "High"], current_rows, p=[0.38, 0.42, 0.20]
            ),
        }
    )
    return reference, current


def write_sample_csvs(
    output_directory: str | Path = "examples",
    *,
    reference_rows: int = 1_200,
    current_rows: int = 1_000,
    random_state: int = 42,
) -> tuple[Path, Path]:
    """Generate and write sample CSV files, returning their paths."""

    output_path = Path(output_directory)
    if output_path.exists() and not output_path.is_dir():
        raise ValueError(f"Output path '{output_path}' exists but is not a directory.")
    output_path.mkdir(parents=True, exist_ok=True)
    reference, current = generate_sample_data(reference_rows, current_rows, random_state)
    reference_path = output_path / "reference_data.csv"
    current_path = output_path / "current_data.csv"
    reference.to_csv(reference_path, index=False)
    current.to_csv(current_path, index=False)
    return reference_path, current_path


if __name__ == "__main__":
    written_paths = write_sample_csvs()
    print(f"Created sample datasets: {written_paths[0]} and {written_paths[1]}")
