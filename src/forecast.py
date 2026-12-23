"""Recursive daily forecasting and a held-out seven-day backtest."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from .evaluate import regression_metrics
from .feature_engineering import (
    FEATURE_COLUMNS, InsufficientHistoryError, _daily_calendar, features_for_next_day,
)

FORECAST_DAYS = 7


def load_forecast_model(model_dir: Path):
    """Load a locally trained model after checking its feature and version metadata."""
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("feature_columns") != list(FEATURE_COLUMNS) or metadata.get("target") != "energy_kwh":
        raise ValueError("Model features or target do not match this project. Retrain the model.")
    if metadata.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Scikit-learn version differs from training. Retrain the model locally.")
    # Joblib files can execute code when loaded. Only load the model generated locally.
    return joblib.load(model_dir / "selected_model.joblib"), metadata


def recursive_forecast(model, history: pd.Series, days: int = FORECAST_DAYS) -> pd.Series:
    """Predict successive days, feeding each prediction back into the history."""
    if isinstance(days, bool) or not isinstance(days, (int, np.integer)) or days < 1:
        raise ValueError("days must be a positive integer.")
    values = _daily_calendar(history)
    predictions = []
    for _ in range(days):
        date = values.index[-1] + pd.offsets.Day()
        features = features_for_next_day(values.tail(30), date)
        output = np.asarray(model.predict(features), dtype=float)
        if output.shape != (1,) or not np.isfinite(output[0]):
            raise ValueError("Model must return one finite prediction per day.")
        # Consumption cannot be negative. Apply the same constraint in backtesting.
        prediction = max(0.0, float(output[0]))
        predictions.append((date, prediction))
        values = pd.concat([values, pd.Series([prediction], index=pd.DatetimeIndex([date]))])
    result = pd.Series(dict(predictions), name="forecast_kwh", dtype=float)
    result.index.name = "date"
    return result


def forecast_from_history(model, daily: pd.Series, days: int = FORECAST_DAYS) -> tuple:
    """Estimate trailing missing days before forecasting after the dataset ends."""
    daily = _daily_calendar(daily)
    last_complete = daily.last_valid_index()
    if last_complete is None:
        raise ValueError("At least one complete day is required.")
    history = daily.loc[:last_complete]
    trailing_days = (daily.index[-1] - last_complete).days
    if trailing_days:
        bridge = recursive_forecast(model, history, trailing_days).rename("estimated_kwh")
        history = pd.concat([history, bridge])
    else:
        bridge = pd.Series(dtype=float, name="estimated_kwh", index=pd.DatetimeIndex([], name="date"))
    return recursive_forecast(model, history, days), bridge


def backtest_forecasts(model, daily: pd.Series, start, end) -> tuple:
    """Evaluate seven-day forecasts at weekly origins within a held-out period."""
    daily = _daily_calendar(daily)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError("Backtest start must precede its end.")
    rows = []
    skipped = 0
    last_start = end - pd.offsets.Day(FORECAST_DAYS - 1)
    for first in pd.date_range(start, last_start, freq="7D"):
        origin = first - pd.offsets.Day()
        actual = daily.loc[first:first + pd.offsets.Day(FORECAST_DAYS - 1)]
        history = daily.loc[:origin]
        if len(actual) != FORECAST_DAYS or actual.isna().any() or history.empty or history.index[-1] != origin:
            skipped += 1
            continue
        try:
            forecast = recursive_forecast(model, history.tail(30))
        except InsufficientHistoryError:
            # A later horizon may need a missing historical lag even when day one is available.
            skipped += 1
            continue
        for horizon, (date, value) in enumerate(forecast.items(), start=1):
            rows.append({"origin": origin, "date": date, "horizon": horizon,
                         "actual_kwh": float(actual.loc[date]), "forecast_kwh": value})
    columns = ["origin", "date", "horizon", "actual_kwh", "forecast_kwh"]
    predictions = pd.DataFrame(rows, columns=columns)
    summary = {"origins": len(rows) // FORECAST_DAYS, "skipped_origins": skipped,
               "overall_metrics": None, "metrics_by_horizon": {}}
    if not predictions.empty:
        summary["overall_metrics"] = regression_metrics(predictions.actual_kwh, predictions.forecast_kwh)
        summary["metrics_by_horizon"] = {
            str(horizon): regression_metrics(group.actual_kwh, group.forecast_kwh)
            for horizon, group in predictions.groupby("horizon")
        }
    return predictions, summary


def save_forecast_chart(daily: pd.Series, forecast: pd.Series, bridge: pd.Series, path: Path) -> None:
    """Plot recent observed days, any estimated bridge, and the future forecast."""
    fig, ax = plt.subplots(figsize=(11, 4))
    try:
        recent = daily.tail(30)
        ax.plot(recent.index, recent, color="#176b87", marker=".", label="Observed complete days")
        if not bridge.empty:
            ax.plot(bridge.index, bridge, color="#64748b", marker="o", linestyle="--", label="Estimated gap")
        ax.plot(forecast.index, forecast, color="#b45309", marker="o", linestyle="--", label="Forecast")
        ax.set(title="Seven-day energy forecast and recent history", xlabel="Date", ylabel="Energy (kWh)")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
