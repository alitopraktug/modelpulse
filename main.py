"""Professional Streamlit interface for the ModelPulse monitoring engine."""

from __future__ import annotations

from io import BytesIO
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from drift_detection import analyze_drift
from performance_monitor import compare_model_performance
from report_generator import (
    generate_csv_report,
    generate_recommendations,
    generate_text_report,
)
from sample_data_generator import generate_sample_data
from schema_validator import SchemaValidationReport, validate_schema
from scoring import HealthScoreResult, calculate_feature_risk_scores, calculate_system_health_score

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_ROWS = 250_000
MAX_COLUMNS = 500
COLORS = {"Low": "#2C7A7B", "Medium": "#D69E2E", "High": "#C53030"}


def _configure_page() -> None:
    st.set_page_config(
        page_title="ModelPulse | Model Monitoring",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root {
            --mp-navy: #12263A;
            --mp-blue: #2B6CB0;
            --mp-teal: #2C7A7B;
            --mp-border: #DCE4EC;
            --mp-muted: #5F6B7A;
            --mp-surface: #F7F9FC;
        }
        .stApp { background: #FFFFFF; color: var(--mp-navy); }
        [data-testid="stSidebar"] { background: var(--mp-surface); border-right: 1px solid var(--mp-border); }
        [data-testid="stHeader"] { background: rgba(255,255,255,.92); }
        .block-container { max-width: 1480px; padding-top: 2.2rem; padding-bottom: 3rem; }
        h1, h2, h3 { color: var(--mp-navy); letter-spacing: -0.025em; }
        h1 { font-size: 2.25rem !important; font-weight: 700 !important; }
        div[data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid var(--mp-border); border-radius: 10px;
            padding: 1rem 1.1rem; box-shadow: 0 2px 10px rgba(18,38,58,.04);
        }
        div[data-testid="stMetricLabel"] { color: var(--mp-muted); }
        .mp-header { border-bottom: 1px solid var(--mp-border); margin-bottom: 1.1rem; padding-bottom: 1rem; }
        .mp-kicker { color: var(--mp-blue); font-weight: 700; font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; }
        .mp-subtitle { color: var(--mp-muted); font-size: 1rem; margin-top: -.5rem; }
        .mp-status {
            display: inline-flex; align-items: center; border: 1px solid var(--mp-border);
            border-radius: 999px; padding: .34rem .72rem; font-weight: 650; font-size: .83rem;
        }
        .mp-rec { background: var(--mp-surface); border-left: 3px solid var(--mp-blue); border-radius: 6px;
            padding: .9rem 1rem; margin-bottom: .7rem; color: var(--mp-navy); }
        .stTabs [data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--mp-border); }
        .stTabs [data-baseweb="tab"] { height: 3rem; padding: 0 .85rem; color: var(--mp-muted); }
        .stTabs [aria-selected="true"] { color: var(--mp-blue) !important; font-weight: 650; }
        .stButton > button, .stDownloadButton > button { border-radius: 7px; border-color: #B8C5D2; }
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _read_csv_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Read and validate an uploaded CSV byte payload."""

    if not content:
        raise ValueError(f"Uploaded file '{filename}' is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file '{filename}' exceeds the 50 MB limit.")
    try:
        frame = pd.read_csv(BytesIO(content))
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Could not read '{filename}' as a valid UTF-8 CSV file.") from exc
    if frame.empty:
        raise ValueError(f"Uploaded file '{filename}' does not contain data rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Uploaded file '{filename}' exceeds the {MAX_ROWS:,}-row limit.")
    if len(frame.columns) > MAX_COLUMNS:
        raise ValueError(f"Uploaded file '{filename}' exceeds the {MAX_COLUMNS}-column limit.")
    if frame.columns.has_duplicates:
        raise ValueError(f"Uploaded file '{filename}' contains duplicate column names.")
    return frame


@st.cache_data(show_spinner=False)
def _run_analysis(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    excluded_columns: tuple[str, ...],
    bins: int,
) -> tuple[pd.DataFrame, SchemaValidationReport]:
    schema_report = validate_schema(reference, current)
    drift_results = analyze_drift(
        reference,
        current,
        exclude_columns=excluded_columns,
        bins=bins,
    )
    return drift_results, schema_report


def _load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    st.sidebar.markdown("### Data source")
    source = st.sidebar.radio(
        "Choose input",
        ["Sample data", "Upload CSV files"],
        label_visibility="collapsed",
    )
    if source == "Sample data":
        reference, current = generate_sample_data()
        return reference, current, "Built-in monitoring scenario"

    reference_file = st.sidebar.file_uploader(
        "Reference CSV", type=["csv"], key="reference_csv"
    )
    current_file = st.sidebar.file_uploader(
        "Current CSV", type=["csv"], key="current_csv"
    )
    if reference_file is None or current_file is None:
        st.markdown(
            """
            <div class="mp-header">
              <div class="mp-kicker">Production model intelligence</div>
              <h1>ModelPulse</h1>
              <div class="mp-subtitle">Upload reference and current CSV files to begin monitoring.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("Both datasets are required. Files are analyzed in memory and are not persisted.")
        st.stop()
    reference = _read_csv_bytes(reference_file.getvalue(), reference_file.name)
    current = _read_csv_bytes(current_file.getvalue(), current_file.name)
    return reference, current, "Uploaded datasets"


def _performance_controls(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> tuple[str | None, str | None, str | None, str]:
    common = [column for column in reference.columns if column in current.columns]
    choices = ["None"] + common
    st.sidebar.markdown("### Model evaluation")
    target_default = choices.index("actual_outcome") if "actual_outcome" in choices else 0
    prediction_default = choices.index("predicted_outcome") if "predicted_outcome" in choices else 0
    probability_default = (
        choices.index("predicted_probability") if "predicted_probability" in choices else 0
    )
    target = st.sidebar.selectbox("Target column", choices, index=target_default)
    prediction = st.sidebar.selectbox("Prediction column", choices, index=prediction_default)
    probability = st.sidebar.selectbox("Probability column", choices, index=probability_default)
    task_type = st.sidebar.selectbox(
        "Task type", ["auto", "classification", "regression"], index=0
    )
    return (
        None if target == "None" else target,
        None if prediction == "None" else prediction,
        None if probability == "None" else probability,
        task_type,
    )


def _gauge(score: HealthScoreResult) -> go.Figure:
    color = "#2C7A7B" if score.score >= 85 else "#D69E2E" if score.score >= 70 else "#C53030"
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score.score,
            number={"suffix": "/100", "font": {"size": 38, "color": "#12263A"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#A0AEC0"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#EDF2F7",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#FFF5F5"},
                    {"range": [50, 70], "color": "#FFFAF0"},
                    {"range": [70, 85], "color": "#FFFFF0"},
                    {"range": [85, 100], "color": "#F0FFF4"},
                ],
            },
        )
    )
    figure.update_layout(height=285, margin=dict(l=25, r=25, t=20, b=15), paper_bgcolor="white")
    return figure


def _severity_chart(drift_results: pd.DataFrame) -> go.Figure:
    counts = drift_results["severity"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    figure = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_map=COLORS,
        labels={"x": "Severity", "y": "Features"},
    )
    figure.update_layout(showlegend=False, height=285, margin=dict(l=20, r=20, t=20, b=20))
    return figure


def _feature_distribution(
    feature: str,
    feature_type: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> go.Figure | None:
    if feature not in reference.columns or feature not in current.columns:
        return None
    if feature_type == "numerical":
        figure = go.Figure()
        figure.add_trace(
            go.Histogram(
                x=reference[feature], name="Reference", opacity=0.68, histnorm="probability",
                marker_color="#2B6CB0",
            )
        )
        figure.add_trace(
            go.Histogram(
                x=current[feature], name="Current", opacity=0.62, histnorm="probability",
                marker_color="#2C7A7B",
            )
        )
        figure.update_layout(barmode="overlay", xaxis_title=feature, yaxis_title="Probability")
    else:
        reference_counts = reference[feature].fillna("Missing").astype(str).value_counts(normalize=True)
        current_counts = current[feature].fillna("Missing").astype(str).value_counts(normalize=True)
        categories = reference_counts.index.union(current_counts.index)
        frame = pd.DataFrame(
            {
                "Category": list(categories) * 2,
                "Share": list(reference_counts.reindex(categories, fill_value=0.0))
                + list(current_counts.reindex(categories, fill_value=0.0)),
                "Dataset": ["Reference"] * len(categories) + ["Current"] * len(categories),
            }
        )
        figure = px.bar(
            frame,
            x="Category",
            y="Share",
            color="Dataset",
            barmode="group",
            color_discrete_map={"Reference": "#2B6CB0", "Current": "#2C7A7B"},
        )
    figure.update_layout(height=360, margin=dict(l=20, r=20, t=25, b=30), legend_title_text="")
    return figure


def _render_header(source_label: str, health: HealthScoreResult) -> None:
    st.markdown(
        f"""
        <div class="mp-header">
          <div class="mp-kicker">Production model intelligence</div>
          <h1>ModelPulse</h1>
          <div class="mp-subtitle">{source_label} &nbsp;·&nbsp; Statistical drift, schema integrity, and performance monitoring</div>
        </div>
        <span class="mp-status">System status: {health.status}</span>
        """,
        unsafe_allow_html=True,
    )


def _render_overview(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_results: pd.DataFrame,
    schema_report: SchemaValidationReport,
    health: HealthScoreResult,
) -> None:
    columns = st.columns(4)
    columns[0].metric("Health score", f"{health.score:.1f}/100")
    columns[1].metric("Analyzed features", len(drift_results))
    columns[2].metric("High-risk features", int((drift_results["severity"] == "High").sum()))
    columns[3].metric("Schema issues", len(schema_report.issues))
    left, right = st.columns([1, 1.35])
    with left:
        st.plotly_chart(_gauge(health), width="stretch", config={"displayModeBar": False})
    with right:
        st.plotly_chart(
            _severity_chart(drift_results), width="stretch", config={"displayModeBar": False}
        )
    st.markdown("#### Dataset profile")
    profile = pd.DataFrame(
        {
            "Dataset": ["Reference", "Current"],
            "Rows": [len(reference), len(current)],
            "Columns": [len(reference.columns), len(current.columns)],
            "Missing cells": [int(reference.isna().sum().sum()), int(current.isna().sum().sum())],
            "Duplicate rows": [int(reference.duplicated().sum()), int(current.duplicated().sum())],
        }
    )
    st.dataframe(profile, hide_index=True, width="stretch")


def _render_schema(schema_report: SchemaValidationReport) -> None:
    left, right, third = st.columns(3)
    left.metric("Reference columns", schema_report.reference_column_count)
    right.metric("Current columns", schema_report.current_column_count)
    third.metric("Compatibility", "Compatible" if schema_report.is_valid else "Action required")
    issues = schema_report.to_dataframe()
    if issues.empty:
        st.success("No schema differences were detected.")
        return
    counts = issues["severity"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    figure = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_map=COLORS,
        labels={"x": "Severity", "y": "Issues"},
    )
    figure.update_layout(showlegend=False, height=260, margin=dict(l=20, r=20, t=15, b=20))
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.dataframe(
        issues[["severity", "code", "column", "reference_type", "current_type", "message"]],
        hide_index=True,
        width="stretch",
    )


def _render_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_results: pd.DataFrame,
) -> None:
    severity_filter = st.multiselect(
        "Severity filter", ["High", "Medium", "Low"], default=["High", "Medium", "Low"]
    )
    filtered = drift_results[drift_results["severity"].isin(severity_filter)]
    st.dataframe(
        filtered[
            [
                "feature",
                "feature_type",
                "severity",
                "psi",
                "ks_statistic",
                "ks_p_value",
                "js_divergence",
                "missing_value_shift",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "psi": st.column_config.NumberColumn(format="%.4f"),
            "ks_statistic": st.column_config.NumberColumn(format="%.4f"),
            "ks_p_value": st.column_config.NumberColumn(format="%.4g"),
            "js_divergence": st.column_config.NumberColumn(format="%.4f"),
            "missing_value_shift": st.column_config.NumberColumn(format="percent"),
        },
    )
    comparable = drift_results[
        drift_results["feature_type"].isin(["numerical", "categorical"])
    ]
    if comparable.empty:
        st.info("No compatible shared features are available for distribution charts.")
        return
    selected = st.selectbox("Inspect feature", comparable["feature"].tolist())
    row = comparable.loc[comparable["feature"] == selected].iloc[0]
    figure = _feature_distribution(selected, str(row["feature_type"]), reference, current)
    if figure is not None:
        st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def _render_performance(
    performance_results: pd.DataFrame | None,
    performance_error: str | None,
) -> None:
    if performance_results is None or performance_results.empty:
        st.info(performance_error or "Select target and prediction columns to evaluate model performance.")
        return
    formatted = performance_results.copy()
    figure = go.Figure()
    figure.add_trace(
        go.Bar(x=formatted["metric"], y=formatted["reference_value"], name="Reference", marker_color="#2B6CB0")
    )
    figure.add_trace(
        go.Bar(x=formatted["metric"], y=formatted["current_value"], name="Current", marker_color="#2C7A7B")
    )
    figure.update_layout(
        barmode="group", height=340, margin=dict(l=20, r=20, t=20, b=70), legend_title_text=""
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.dataframe(
        formatted[
            ["metric", "reference_value", "current_value", "delta", "change_percent", "severity"]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "reference_value": st.column_config.NumberColumn(format="%.4f"),
            "current_value": st.column_config.NumberColumn(format="%.4f"),
            "delta": st.column_config.NumberColumn(format="%+.4f"),
            "change_percent": st.column_config.NumberColumn("Degradation", format="%.2f%%"),
        },
    )


def _render_risk_dashboard(
    drift_results: pd.DataFrame,
    health: HealthScoreResult,
) -> None:
    risk = calculate_feature_risk_scores(drift_results).sort_values("risk_score", ascending=True)
    figure = px.bar(
        risk,
        x="risk_score",
        y="feature",
        color="severity",
        orientation="h",
        color_discrete_map=COLORS,
        labels={"risk_score": "Risk score", "feature": "Feature"},
    )
    figure.update_layout(
        height=max(340, len(risk) * 34), margin=dict(l=20, r=20, t=20, b=25), legend_title_text=""
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    component_rows = [
        {"Component": "Feature drift", "Health": health.drift_health},
        {"Component": "Schema integrity", "Health": health.schema_health},
        {"Component": "Model performance", "Health": health.performance_health},
    ]
    components = pd.DataFrame(component_rows).dropna()
    component_figure = px.bar(
        components,
        x="Component",
        y="Health",
        range_y=[0, 100],
        color="Health",
        color_continuous_scale=["#C53030", "#D69E2E", "#2C7A7B"],
    )
    component_figure.update_layout(
        height=300, margin=dict(l=20, r=20, t=20, b=30), coloraxis_showscale=False
    )
    st.plotly_chart(component_figure, width="stretch", config={"displayModeBar": False})


def _render_recommendations(recommendations: list[str]) -> None:
    st.caption("Prioritized actions derived directly from the current analysis.")
    for index, recommendation in enumerate(recommendations, start=1):
        st.markdown(
            f'<div class="mp-rec"><strong>{index:02d}</strong>&nbsp;&nbsp;{recommendation}</div>',
            unsafe_allow_html=True,
        )


def _render_export(
    drift_results: pd.DataFrame,
    schema_report: SchemaValidationReport,
    health: HealthScoreResult,
    performance_results: pd.DataFrame | None,
) -> None:
    st.markdown("#### Export monitoring report")
    st.caption("CSV provides structured records. TXT provides an executive summary and actions.")
    csv_report = generate_csv_report(
        drift_results, schema_report, health, performance_results
    )
    text_report = generate_text_report(
        drift_results, schema_report, health, performance_results
    )
    left, right = st.columns(2)
    left.download_button(
        "Download CSV report",
        data=csv_report.encode("utf-8"),
        file_name="modelpulse_report.csv",
        mime="text/csv",
        width="stretch",
    )
    right.download_button(
        "Download TXT report",
        data=text_report.encode("utf-8"),
        file_name="modelpulse_report.txt",
        mime="text/plain",
        width="stretch",
    )
    with st.expander("Report preview"):
        st.code(text_report, language="text")


def main() -> None:
    """Run the ModelPulse Streamlit application."""

    _configure_page()
    try:
        reference, current, source_label = _load_datasets()
    except (TypeError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    st.sidebar.markdown("### Drift configuration")
    shared_columns = [column for column in reference.columns if column in current.columns]
    suggested_exclusions = [
        column
        for column in ["actual_outcome", "predicted_outcome", "predicted_probability"]
        if column in shared_columns
    ]
    excluded = st.sidebar.multiselect(
        "Exclude from feature drift",
        shared_columns,
        default=suggested_exclusions,
        help="Targets, predictions, and identifier columns should normally be excluded.",
    )
    bins = st.sidebar.slider("Numerical PSI bins", min_value=5, max_value=20, value=10)
    target, prediction, probability, task_type = _performance_controls(reference, current)

    try:
        drift_results, schema_report = _run_analysis(
            reference, current, tuple(sorted(excluded)), bins
        )
    except (TypeError, ValueError) as exc:
        st.error(f"Analysis could not be completed: {exc}")
        st.stop()

    performance_results: pd.DataFrame | None = None
    performance_error: str | None = None
    if target and prediction:
        try:
            selected_probability = probability if task_type != "regression" else None
            performance_results = compare_model_performance(
                reference,
                current,
                target_column=target,
                prediction_column=prediction,
                probability_column=selected_probability,
                task_type=task_type,
            )
        except (TypeError, ValueError) as exc:
            performance_error = str(exc)
    else:
        performance_error = "Select target and prediction columns in the sidebar to enable evaluation."

    health = calculate_system_health_score(
        drift_results,
        schema_report=schema_report,
        performance_results=performance_results,
    )
    recommendations = generate_recommendations(
        drift_results, schema_report, performance_results
    )
    _render_header(source_label, health)

    tabs = st.tabs(
        [
            "Overview",
            "Schema Validation",
            "Feature Drift",
            "Model Performance",
            "Risk Dashboard",
            "Recommendations",
            "Export Report",
        ]
    )
    with tabs[0]:
        _render_overview(reference, current, drift_results, schema_report, health)
    with tabs[1]:
        _render_schema(schema_report)
    with tabs[2]:
        _render_feature_drift(reference, current, drift_results)
    with tabs[3]:
        _render_performance(performance_results, performance_error)
    with tabs[4]:
        _render_risk_dashboard(drift_results, health)
    with tabs[5]:
        _render_recommendations(recommendations)
    with tabs[6]:
        _render_export(drift_results, schema_report, health, performance_results)

    with st.sidebar.expander("Dataset preview"):
        st.caption("Reference")
        st.dataframe(reference.head(5), hide_index=True)
        st.caption("Current")
        st.dataframe(current.head(5), hide_index=True)


if __name__ == "__main__":
    main()
