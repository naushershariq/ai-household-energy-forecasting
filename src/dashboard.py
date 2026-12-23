"""Dashboard views backed by the project's generated data and reports."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .eda import monthly_summary, weekday_summary
from .feature_engineering import _daily_calendar

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {
    "seasonal_naive": "Seasonal naive",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Histogram Gradient Boosting",
}


@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def _read_csv(path: str, modified: int, size: int) -> pd.DataFrame:
    # File metadata is part of the cache key so regenerated reports are refreshed.
    return pd.read_csv(path)


@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def _read_json(path: str, modified: int, size: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _artifact(relative: str, command: str) -> tuple:
    path = PROJECT_ROOT / relative
    if not path.is_file():
        raise ValueError(f"Missing {relative}. Run {command} in the project terminal.")
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def _table(relative: str, command: str, columns: set) -> pd.DataFrame:
    frame = _read_csv(*_artifact(relative, command))
    if not columns.issubset(frame.columns):
        raise ValueError(f"{relative} has unexpected columns. Run {command} again.")
    if "date" in columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    return frame


def _daily() -> pd.Series:
    frame = _table("data/processed/daily_energy.csv", "python scripts/download_data.py", {"date", "energy_kwh"})
    return _daily_calendar(frame.set_index("date")["energy_kwh"])


def overview_view() -> None:
    st.title("Household energy overview")
    st.caption("Historical electricity consumption · UCI household dataset")
    daily = _daily()
    complete = daily.dropna()
    if complete.empty:
        st.warning("No complete daily observations are available.")
        return
    with st.container(horizontal=True):
        st.metric("Total complete-day energy", f"{complete.sum():,.1f} kWh", border=True)
        st.metric("Average daily energy", f"{complete.mean():.2f} kWh", border=True)
        st.metric("Highest daily energy", f"{complete.max():.2f} kWh", border=True)
    st.caption(f"Highest day {complete.idxmax().date()} · {len(complete):,} complete days · "
               f"{daily.isna().sum():,} incomplete days excluded")
    with st.container(border=True):
        st.subheader("Historical trend")
        trend = pd.DataFrame({"Daily energy": daily, "30-day average": daily.rolling(30, min_periods=24).mean()})
        st.line_chart(trend, y_label="Energy (kWh)")
    st.caption("Daily targets require 1,440 valid minute readings. Gaps indicate incomplete days.")


def historical_view() -> None:
    st.title("Historical analysis")
    daily = _daily()
    dates = st.date_input("Date range", value=(daily.index[0].date(), daily.index[-1].date()),
                          min_value=daily.index[0].date(), max_value=daily.index[-1].date())
    if len(dates) != 2:
        st.info("Select both a start and an end date.")
        return
    selected = daily.loc[str(dates[0]):str(dates[1])]
    if selected.dropna().empty:
        st.warning("No complete days in the selected range.")
        return
    st.subheader("Daily consumption")
    st.line_chart(selected.rename("Energy (kWh)"))
    st.subheader("Monthly consumption")
    st.bar_chart(monthly_summary(selected)[["energy_kwh"]], y_label="Energy (kWh)")
    st.caption("Monthly totals include complete days in the selected range only.")
    left, right = st.columns(2)
    with left:
        st.subheader("Weekday pattern")
        means = weekday_summary(selected)
        weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        weekday_data = pd.DataFrame({"weekday": weekdays, "mean_kwh": means.to_numpy()})
        st.vega_lite_chart(weekday_data, spec={
            "mark": "bar",
            "encoding": {
                "x": {"field": "weekday", "type": "ordinal", "sort": weekdays, "title": "Weekday"},
                "y": {"field": "mean_kwh", "type": "quantitative", "title": "Mean energy (kWh)"},
            },
        })
    with right:
        st.subheader("Daily distribution")
        counts, edges = np.histogram(selected.dropna(), bins=15)
        histogram = pd.DataFrame({"bin_start": edges[:-1], "bin_end": edges[1:], "days": counts})
        st.vega_lite_chart(histogram, spec={
            "mark": "bar",
            "encoding": {
                "x": {"field": "bin_start", "type": "quantitative", "title": "Daily energy (kWh)"},
                "x2": {"field": "bin_end"},
                "y": {"field": "days", "type": "quantitative", "title": "Number of days"},
            },
        })


def forecast_view() -> None:
    st.title("Seven-day forecast")
    command = "python scripts/forecast_week.py"
    forecast = _table("reports/forecast/forecast.csv", command, {"date", "forecast_kwh"}).set_index("date")
    report = _read_json(*_artifact("reports/forecast/forecast_report.json", command))
    if forecast.empty:
        raise ValueError("The forecast table is empty.")
    st.caption(f"Model {MODEL_NAMES.get(report['model'], report['model'])} · "
               f"Forecast after dataset end {report['dataset_end']}")
    with st.container(horizontal=True):
        st.metric("Forecast daily average", f"{forecast.forecast_kwh.mean():.2f} kWh", border=True)
        recent = report.get("recent_30_day_observed_mean_kwh")
        st.metric("Recent observed average", f"{recent:.2f} kWh" if recent is not None else "Unavailable", border=True)
    daily = _daily().tail(30).rename("Observed energy")
    bridge = pd.Series({pd.Timestamp(date): value for date, value in report.get("estimated_bridge", {}).items()},
                       dtype=float, name="Estimated gap")
    chart = pd.concat([daily, bridge, forecast.forecast_kwh.rename("Forecast energy")], axis=1).sort_index()
    st.subheader("Recent history and forecast")
    st.line_chart(chart, y_label="Energy (kWh)")
    st.caption("Gap estimates are used when the dataset ends with incomplete days. Forecasts are estimates and cannot guarantee future usage.")
    st.dataframe(forecast.reset_index(), hide_index=True, column_config={
        "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
        "forecast_kwh": st.column_config.NumberColumn("Forecast (kWh)", format="%.2f"),
    })
    scores = report.get("backtest", {}).get("overall_metrics")
    if scores:
        st.caption(f"Historical seven-day backtest MAE {scores['mae']:.2f} kWh across "
                   f"{report['backtest']['origins']} weekly origins.")


def anomaly_view() -> None:
    st.title("Anomaly detection")
    results = _table("reports/anomalies/anomalies.csv", "python scripts/detect_anomalies.py",
                     {"date", "actual_kwh", "reference_kwh", "threshold_kwh", "status", "is_anomaly"})
    results = results.set_index("date")
    high = results.loc[results.is_anomaly == True]
    st.metric("Flagged high days", f"{len(high):,}", border=True)
    st.caption("Flags compare each day with a threshold based on the previous 28 days. They do not confirm equipment faults.")
    st.subheader("Consumption and threshold")
    st.line_chart(results[["actual_kwh", "threshold_kwh"]].rename(columns={
        "actual_kwh": "Actual energy", "threshold_kwh": "High-use threshold"}), y_label="Energy (kWh)")
    st.subheader("Flagged days")
    if high.empty:
        st.info("No high-consumption days were flagged.")
    else:
        st.scatter_chart(high.reset_index(), x="date", y="actual_kwh", x_label="Date", y_label="Energy (kWh)")
        st.dataframe(high[["actual_kwh", "reference_kwh", "threshold_kwh", "status"]].reset_index(), hide_index=True)
    with st.expander("All daily statuses"):
        st.dataframe(results.reset_index(), hide_index=True)


def model_view() -> None:
    st.title("Model performance")
    command = "python scripts/train_models.py"
    metrics = _table("reports/model_evaluation/metrics.csv", command, {"split", "model", "mae", "rmse", "r2"})
    metadata = _read_json(*_artifact("models/metadata.json", command))
    st.caption(f"Selected model {MODEL_NAMES.get(metadata['selected_model'], metadata['selected_model'])} · "
               "Chosen using validation MAE")
    split = st.segmented_control("Evaluation period", ["validation", "test"], default="test")
    if split is None:
        return
    comparison = metrics.loc[metrics.split == split].copy()
    if comparison.empty:
        raise ValueError("No metrics are available for this period.")
    comparison["model"] = comparison.model.map(lambda name: MODEL_NAMES.get(name, name))
    st.subheader("Model comparison")
    st.dataframe(comparison.drop(columns="split").rename(columns={
        "model": "Model", "mae": "MAE (kWh)", "rmse": "RMSE (kWh)", "r2": "R²",
        "mape_percent": "MAPE (%)",
    }), hide_index=True)
    st.bar_chart(comparison, x="model", y="mae", y_label="MAE (kWh)")
    st.caption("Lower MAE and RMSE are better. Higher R² is better. Selection used validation MAE.")
    model = st.selectbox("Prediction model", list(MODEL_NAMES),
                         index=list(MODEL_NAMES).index(metadata["selected_model"]),
                         format_func=MODEL_NAMES.get)
    predictions = _table(f"reports/model_evaluation/{split}_predictions.csv", command,
                         {"date", "actual", model}).set_index("date")
    st.subheader("Actual vs predicted")
    st.line_chart(predictions[["actual", model]].rename(columns={model: "Predicted"}), y_label="Energy (kWh)")
    st.subheader("Residual analysis")
    residuals = pd.DataFrame({"Predicted energy": predictions[model],
                              "Residual (actual − predicted)": predictions.actual - predictions[model]})
    st.scatter_chart(residuals, x="Predicted energy", y="Residual (actual − predicted)")
    st.caption("A residual near zero indicates a smaller error. Test predictions use observed prior-day inputs.")
