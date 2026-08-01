<div align="center">

# ModelPulse

### Machine Learning Model Monitoring & Data Drift Analysis

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SciPy](https://img.shields.io/badge/SciPy-Statistics-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Metrics-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pytest](https://img.shields.io/badge/pytest-Tested-0A9EDC?logo=pytest&logoColor=white)](https://pytest.org/)

**ModelPulse** is a local-first monitoring platform that detects data drift, validates production schemas, compares model performance, and converts monitoring signals into an explainable health score.

[Features](#-core-features) · [How It Works](#-how-it-works) · [Installation](#-installation) · [Testing](#-testing)

</div>

---

## Overview

A machine learning model can lose reliability even when the surrounding application continues to run normally. Input distributions change, new categories appear, expected columns disappear, and prediction quality may decline as real-world behavior evolves.

ModelPulse provides a focused workspace for comparing a trusted **reference dataset** with **current production data**. It combines statistical drift detection, schema validation, data-quality monitoring, and model evaluation in one Streamlit dashboard.

The platform runs without external APIs, paid services, databases, secret keys, or Docker. Uploaded datasets are processed in memory and are not persisted by the application.

---

## Core Features

### Data Drift Detection

- Numerical drift analysis with **Population Stability Index**
- Two-sample **Kolmogorov-Smirnov testing**
- Categorical drift analysis with **Jensen-Shannon divergence**
- Independent missing-value shift measurement
- Reference-based PSI binning for consistent comparisons
- `Low`, `Medium`, and `High` severity for every analyzed feature

### Schema & Data Quality Monitoring

- Missing and newly introduced columns
- Incompatible logical data types
- Compatible pandas dtype changes
- Duplicate column names
- Shared-column order changes
- Missing-cell and duplicate-row summaries

### Model Performance Monitoring

- Classification and regression support
- Reference-versus-current metric comparison
- Direction-aware performance degradation
- Metric-level severity assessment
- Optional probability-based ROC AUC analysis

### Risk & Reporting

- Explainable system health score from `0` to `100`
- Feature-level risk ranking
- Component-level health breakdown
- Prioritized monitoring recommendations
- Downloadable CSV and TXT reports
- Interactive Plotly visualizations

---

## How It Works

```text
Reference CSV                 Current CSV
      │                            │
      └──────────┬─────────────────┘
                 ↓
        Input & Schema Validation
                 ↓
     ┌───────────┼────────────┐
     │           │            │
 Numerical   Categorical    Missingness
   Drift        Drift          Shift
     │           │            │
     └───────────┼────────────┘
                 ↓
     Model Performance Comparison
                 ↓
      Explainable Health Scoring
                 ↓
      Dashboard & Exported Reports
```

1. Load the built-in sample scenario or upload reference and current CSV files.
2. Exclude targets, predictions, probabilities, and identifiers from feature drift.
3. Select target and prediction columns when model labels are available.
4. Review system health, schema integrity, drift metrics, and model degradation.
5. Export structured findings or an executive monitoring summary.

---

## Statistical Analysis

### Numerical Drift

| Method | What it measures | Medium | High |
|---|---|---:|---:|
| Population Stability Index | Distribution change across reference quantile bins | `>= 0.10` | `>= 0.25` |
| Kolmogorov-Smirnov test | Maximum distance between empirical distributions | Effect size + `p < 0.05` | Effect size + `p < 0.01` |
| Missing-value shift | Absolute difference between missing rates | `>= 5%` | `>= 15%` |

PSI boundaries are learned only from reference data and then applied unchanged to the current dataset. This prevents production data from redefining its own baseline.

### Categorical Drift

| Method | What it measures | Medium | High |
|---|---|---:|---:|
| Jensen-Shannon divergence | Distance between category distributions | `>= 0.05` | `>= 0.15` |
| Missing-value shift | Absolute difference between missing rates | `>= 5%` | `>= 15%` |

The categorical comparison uses the union of reference and current categories. New and disappearing categories therefore contribute directly to drift severity.

---

## Model Performance

ModelPulse evaluates existing labels and predictions. It does not train, modify, or automatically replace a model.

### Classification Metrics

- Accuracy
- Balanced Accuracy
- Weighted Precision
- Weighted Recall
- Weighted F1 Score
- ROC AUC for binary probability outputs

### Regression Metrics

- Mean Absolute Error
- Root Mean Squared Error
- R-squared

Each metric is evaluated according to its correct direction. A decrease in F1 score and an increase in RMSE are both treated as degradation, despite having opposite numerical directions.

---

## System Health Score

The final score combines every available monitoring component:

| Component | Weight |
|---|---:|
| Feature Drift | 60% |
| Schema Integrity | 25% |
| Model Performance | 15% |

If model labels are unavailable, the performance component is removed and the remaining weights are normalized. Missing optional labels do not create an artificial penalty.

| Score | Status | Interpretation |
|---:|---|---|
| `85–100` | Healthy | No material intervention required |
| `70–84.9` | Monitor | Review developing signals |
| `50–69.9` | Degraded | Investigation and corrective action recommended |
| `0–49.9` | Critical | Immediate review required |

A high-severity schema issue caps the final status at `Degraded`, even when the numerical score would otherwise indicate a healthier state.

---

## Dashboard

The Streamlit interface is organized into seven focused views:

| Tab | Purpose |
|---|---|
| **Overview** | Health score, monitoring indicators, severity distribution, and dataset profile |
| **Schema Validation** | Column compatibility and type-change findings |
| **Feature Drift** | Statistical metrics, filters, and distribution comparisons |
| **Model Performance** | Reference/current metrics and degradation analysis |
| **Risk Dashboard** | Feature risk ranking and component health |
| **Recommendations** | Prioritized actions derived from detected issues |
| **Export Report** | Downloadable CSV and TXT monitoring reports |

---

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Plotly
- Pytest

---

## Project Structure

```text
modelpulse/
│
├── main.py                       # Streamlit dashboard
├── drift_detection.py            # Numerical and categorical drift engine
├── schema_validator.py            # Schema comparison and issue reporting
├── scoring.py                     # Feature risk and system health scoring
├── performance_monitor.py         # Model metric comparison
├── report_generator.py            # Reports and recommendations
├── sample_data_generator.py       # Deterministic sample datasets
│
├── examples/
│   ├── reference_data.csv
│   └── current_data.csv
│
├── tests/
│   ├── test_drift_detection.py
│   ├── test_performance_monitor.py
│   └── test_scoring.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

The statistical engine does not depend on Streamlit. Its functions can be imported independently into notebooks, scripts, tests, or future batch-monitoring workflows.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/alitopraktug/modelpulse.git
cd modelpulse
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

---

## Run the Application

```bash
python -m streamlit run main.py
```

Open the local address shown in the terminal, usually:

```text
http://localhost:8501
```

The built-in monitoring scenario opens by default, so the complete dashboard can be explored without preparing a dataset.

---

## Example Data

The repository includes deterministic reference and current datasets:

- `examples/reference_data.csv`
- `examples/current_data.csv`

The current sample intentionally includes:

- Numerical distribution changes
- New categorical values
- Increased missingness
- Reduced model quality
- A missing reference column
- A newly introduced column

Regenerate both files with:

```bash
python sample_data_generator.py
```

---

## Using Your Own Data

Upload two CSV files through the application sidebar:

- **Reference CSV** — a trusted baseline, training period, or validation period
- **Current CSV** — the latest production or monitoring period

Column names must be strings, and duplicate names are rejected. For model performance monitoring, both files must contain the selected target and prediction columns. A probability column is optional for binary classification.

Targets, model outputs, and identifier columns should normally be excluded from feature-drift scoring.

---

## Testing

Run the complete test suite:

```bash
python -m pytest -q
```

The test suite covers:

- PSI and KS behavior under stable and shifted distributions
- Jensen-Shannon divergence boundaries
- Missing-value shifts
- Schema and data-type changes
- Severity assignment
- Health-score boundaries and component weighting
- Classification and regression degradation
- CSV and TXT report generation

---

## Privacy & Responsible Use

- Uploaded datasets are processed in memory.
- The application does not require an external API or cloud model.
- No secret keys, user accounts, or databases are used.
- Reports contain analytical results rather than hidden model logic.
- Monitoring results should support investigation, not replace domain review.
- Sensitive production data should only be used in an appropriately secured deployment.

---

## Limitations

- Statistical significance can increase with very large datasets even when practical drift is small.
- Small datasets may not provide enough evidence for stable distribution comparisons.
- Feature importance is not currently used when aggregating drift severity.
- Model performance requires ground-truth labels and prediction columns in both periods.
- Uploaded CSV files must fit within the configured in-memory processing limits.

---

## Future Improvements

- Configurable feature weights and alert thresholds
- Multiple-testing correction across statistical tests
- Time-window monitoring across more than two datasets
- Model calibration and fairness monitoring
- Automated HTML and PDF reports
- Streamlit Community Cloud deployment
- Continuous monitoring through scheduled batch jobs

---

## Project Purpose

ModelPulse is a portfolio project demonstrating:

- Production-oriented machine learning monitoring
- Statistical data drift analysis
- Explainable risk scoring
- Defensive data validation
- Modular Python architecture
- Interactive analytical dashboard development
- Testable separation between analytics and presentation layers

---

## Developer

**Ali Toprak Tuğtekin**

Computer Engineering Student

- GitHub: [alitopraktug](https://github.com/alitopraktug)
- LinkedIn: [Ali Toprak Tuğtekin](https://linkedin.com/in/ali-toprak-tuğtekin-b97b11341)

---

<div align="center">

Built as an explainable and local-first approach to production ML monitoring.

</div>
