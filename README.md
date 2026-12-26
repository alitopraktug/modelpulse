# ModelPulse

Compares new data with the data a model was trained on, and shows what changed: drifted features, a broken schema, worse predictions. Everything runs locally.

![Overview of the built-in example: health score 36.2 of 100, 6 of 8 features at high risk, 2 schema issues](docs/dashboard.png)

The screenshot shows the built-in example. Its data was changed on purpose: shifted values, new categories, a missing column, a new column and worse predictions.

## What it checks

| Check | Method | Medium | High |
|---|---|---|---|
| Numerical drift | Population Stability Index | ≥ 0.10 | ≥ 0.25 |
| Numerical drift | Kolmogorov-Smirnov test | ≥ 0.10 and p < 0.05 | ≥ 0.20 and p < 0.01 |
| Categorical drift | Jensen-Shannon divergence | ≥ 0.05 | ≥ 0.15 |
| Missing values | difference between the missing rates | ≥ 5% | ≥ 15% |
| Schema | missing, new and duplicate columns, changed types and order | | |
| Model quality | accuracy, precision, recall, F1, ROC AUC, or MAE, RMSE, R² | | |

The PSI bins come from the reference data only, so new data cannot redefine its own baseline.

## Health score

Feature drift counts for 60%, the schema for 25% and model quality for 15%. Without labels, model quality is left out and the other weights are scaled up. A serious schema problem caps the status at "Degraded", whatever the number says.

| Score | Status |
|---|---|
| 85 to 100 | Healthy |
| 70 to 84.9 | Monitor |
| 50 to 69.9 | Degraded |
| 0 to 49.9 | Critical |

The weights and limits are my own choice, not a standard.

## Run

```bash
git clone https://github.com/alitopraktug/modelpulse.git
cd modelpulse
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt        # Windows: .venv\Scripts\python
.venv/bin/python -m streamlit run main.py                  # http://localhost:8501
.venv/bin/python -m pytest -q
```

The example opens by default. To use your own data, upload a reference and a current CSV file in the sidebar, and exclude targets, predictions and identifiers from the drift check. Reports can be downloaded as CSV and TXT.

## Structure

| File | Responsibility |
|---|---|
| `drift_detection.py`, `schema_validator.py`, `performance_monitor.py` | The checks |
| `scoring.py` | Risk per feature and the health score |
| `report_generator.py` | Recommendations and reports |
| `main.py` | Streamlit dashboard. The checks do not depend on it |
| `sample_data_generator.py` | Creates the example in `examples/` |

## Limits

- With a lot of data, even harmless differences become statistically significant. That is why the Kolmogorov-Smirnov check also needs a minimum distance.
- Many tests run at once, without a correction for that.
- All features count the same, however important they are for the model.
- It compares two files. It does not watch a running system.

**Built with:** Python, pandas, SciPy, scikit-learn, Streamlit, Plotly, pytest

## License

Released under the [MIT License](LICENSE).

## Author

[Ali Toprak Tuğtekin](https://github.com/alitopraktug), final-year Computer Engineering student
