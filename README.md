# ModelPulse

ModelPulse is a local-first machine learning monitoring and data drift analysis platform. It compares a reference dataset with current production data, identifies distribution and schema changes, evaluates model performance, and summarizes operational risk through an explainable system health score.

The project is designed for teams that need a lightweight monitoring workflow without external APIs, paid services, databases, credentials, or Docker.

## Why ModelPulse

Machine learning systems can degrade even when the application around them continues to operate normally. Input distributions change, categories appear or disappear, data contracts break, and model quality can decline as real-world behavior evolves.

ModelPulse brings these signals into one monitoring workspace:

- Detect numerical drift with Population Stability Index and the Kolmogorov-Smirnov test.
- Detect categorical drift with Jensen-Shannon divergence.
- Measure changes in missing-value rates.
- Identify missing, new, reordered, and type-incompatible columns.
- Compare classification or regression performance between two periods.
- Assign `Low`, `Medium`, or `High` severity to every analyzed feature.
- Calculate a transparent system health score from 0 to 100.
- Export structured CSV and executive TXT reports.

## Monitoring Workflow

```mermaid
flowchart LR
    A[Reference CSV] --> C[Input validation]
    B[Current CSV] --> C
    C --> D[Schema validation]
    C --> E[Feature drift analysis]
    C --> F[Model performance comparison]
    D --> G[System health score]
    E --> G
    F --> G
    G --> H[Dashboard and reports]
```

1. Load the built-in monitoring scenario or upload reference and current CSV files.
2. Exclude targets, predictions, probability outputs, and identifiers from feature drift.
3. Select optional target and prediction columns for model evaluation.
4. Review system health, schema issues, feature drift, and model degradation.
5. Download the complete findings as CSV or TXT.

## Statistical Methods

### Numerical Features

| Method | Purpose | Initial severity thresholds |
|---|---|---|
| Population Stability Index | Measures changes across reference-based quantile bins | Medium: `>= 0.10`, High: `>= 0.25` |
| Kolmogorov-Smirnov test | Detects differences between empirical distributions | Uses both effect size and p-value |
| Missing-value shift | Measures the absolute difference in missing rates | Medium: `>= 5%`, High: `>= 15%` |

PSI bin boundaries are learned exclusively from the reference dataset and reused for the current dataset. This prevents current data from redefining the baseline.

### Categorical Features

| Method | Purpose | Initial severity thresholds |
|---|---|---|
| Jensen-Shannon divergence | Measures the distance between category distributions | Medium: `>= 0.05`, High: `>= 0.15` |
| Missing-value shift | Measures the absolute difference in missing rates | Medium: `>= 5%`, High: `>= 15%` |

The categorical comparison uses the union of reference and current categories, allowing new and disappearing categories to influence drift severity.

## Schema Validation

Schema validation reports:

- Missing expected columns
- New columns
- Incompatible logical types
- Compatible dtype changes
- Duplicate column names
- Shared-column order changes

Missing columns, incompatible logical types, and duplicate names are treated as high-severity issues. Results remain structured so individual problems can be reviewed without losing the rest of the analysis.

## Model Performance

ModelPulse evaluates precomputed targets and predictions; it does not train or modify a model.

Classification metrics:

- Accuracy
- Balanced accuracy
- Weighted precision
- Weighted recall
- Weighted F1 score
- ROC AUC when binary probabilities are available

Regression metrics:

- Mean absolute error
- Root mean squared error
- R-squared

Each metric is compared with its reference-period value. The degradation calculation accounts for whether higher or lower values are preferable.

## System Health Score

The score combines available monitoring components:

| Component | Weight |
|---|---:|
| Feature drift | 60% |
| Schema integrity | 25% |
| Model performance | 15% |

Unavailable optional components are removed and the remaining weights are normalized. Missing model labels therefore do not create an artificial penalty.

Status bands:

- `85–100`: Healthy
- `70–84.9`: Monitor
- `50–69.9`: Degraded
- `0–49.9`: Critical

A high-severity schema issue caps the final status at `Degraded`, even when the numerical score would otherwise indicate a healthier state.

## Dashboard

The Streamlit application provides seven focused views:

1. **Overview** — health score, key indicators, severity distribution, and dataset profile
2. **Schema Validation** — column and type compatibility findings
3. **Feature Drift** — metric table, severity filters, and distribution comparisons
4. **Model Performance** — reference/current metric comparison and degradation
5. **Risk Dashboard** — feature-level risk and component health
6. **Recommendations** — prioritized actions derived from the analysis
7. **Export Report** — downloadable CSV and TXT reports

## Quick Start

### Requirements

- Python 3.11 or newer

### Installation

```bash
git clone https://github.com/alitopraktug/modelpulse.git
cd modelpulse
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS or Linux
source .venv/bin/activate
```

Install dependencies and start the application:

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Open `http://localhost:8501` if the browser does not open automatically.

## Example Data

The repository includes deterministic sample files:

- `examples/reference_data.csv`
- `examples/current_data.csv`

The current sample intentionally contains numerical drift, category changes, increased missingness, model degradation, a removed column, and a new column. Regenerate the files with:

```bash
python sample_data_generator.py
```

## Using Your Own Data

Upload two CSV files through the sidebar:

- **Reference CSV:** the trusted baseline or training/validation period
- **Current CSV:** the latest production or monitoring period

Column names must be strings and duplicate names are rejected. Both datasets are processed in memory. Uploaded data is not persisted by the application.

For performance monitoring, both files must contain the selected target and prediction columns. A probability column is optional for binary classification.

## Project Structure

```text
modelpulse/
├── main.py                       # Streamlit application
├── drift_detection.py            # Numerical and categorical drift engine
├── schema_validator.py            # Schema comparison and issue reporting
├── scoring.py                     # Feature risk and system health scoring
├── performance_monitor.py         # Model metric comparison
├── report_generator.py            # CSV, TXT, and recommendation generation
├── sample_data_generator.py       # Deterministic sample datasets
├── examples/                      # Ready-to-use reference and current CSV files
├── tests/                         # Unit and integration-focused tests
├── requirements.txt
└── .gitignore
```

The analytical modules do not depend on Streamlit. They can be imported independently into notebooks, scripts, test suites, or future batch monitoring jobs.

## Testing

Run the complete test suite:

```bash
python -m pytest -q
```

The tests cover statistical metrics, severity classification, schema changes, health scoring, model performance direction, and report generation.

## Privacy and Deployment

ModelPulse uses no external API, paid service, secret key, database, or telemetry integration. It can run locally or be deployed to a standard Streamlit-compatible Python environment.

For production deployments, configure upload limits and infrastructure-level access controls according to the sensitivity of the monitored data.
