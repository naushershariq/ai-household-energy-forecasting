"""Tests for recursive forecasts and held-out backtesting."""

import json

import numpy as np
import pandas as pd
import pytest

from src.forecast import backtest_forecasts, forecast_from_history, load_forecast_model, recursive_forecast


class IncrementModel:
    def predict(self, features):
        return features["lag_1"].to_numpy() + 1


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.array([self.value])


def history():
    return pd.Series(np.arange(1, 61, dtype=float),
                     index=pd.date_range("2020-01-01", periods=60), name="energy_kwh")


def test_predictions_feed_back_without_mutating_history():
    daily = history()
    original = daily.copy()
    forecast = recursive_forecast(IncrementModel(), daily)
    assert len(forecast) == 7
    assert forecast.iloc[0] == 61
    assert forecast.iloc[-1] == 67
    assert forecast.index[0] == daily.index[-1] + pd.offsets.Day()
    pd.testing.assert_series_equal(daily, original)


def test_trailing_missing_days_are_estimated_before_forecast():
    daily = history()
    daily.iloc[-2:] = np.nan
    forecast, bridge = forecast_from_history(IncrementModel(), daily)
    assert list(bridge) == [59, 60]
    assert bridge.index[-1] == daily.index[-1]
    assert forecast.index[0] == daily.index[-1] + pd.offsets.Day()
    assert forecast.iloc[0] == 61


def test_negative_predictions_are_clipped_and_invalid_outputs_rejected():
    assert (recursive_forecast(ConstantModel(-3), history()) == 0).all()
    with pytest.raises(ValueError, match="finite prediction"):
        recursive_forecast(ConstantModel(np.nan), history())
    with pytest.raises(ValueError, match="positive integer"):
        recursive_forecast(IncrementModel(), history(), days=0)


def test_missing_required_history_is_rejected():
    daily = history()
    daily.iloc[-1] = np.nan
    with pytest.raises(ValueError, match="Insufficient history"):
        recursive_forecast(IncrementModel(), daily)


def test_backtest_does_not_use_actuals_inside_forecast_window():
    daily = history()
    start = daily.index[40]
    end = daily.index[46]
    first, scores = backtest_forecasts(IncrementModel(), daily, start, end)
    changed = daily.copy()
    changed.loc[start:end] = 1000
    second, _ = backtest_forecasts(IncrementModel(), changed, start, end)
    assert scores["origins"] == 1
    assert len(first) == 7
    pd.testing.assert_series_equal(first.forecast_kwh, second.forecast_kwh)
    assert scores["overall_metrics"]["mae"] == 0


def test_backtest_skips_incomplete_targets():
    daily = history()
    daily.iloc[43] = np.nan
    predictions, scores = backtest_forecasts(IncrementModel(), daily, daily.index[40], daily.index[46])
    assert predictions.empty
    assert scores["skipped_origins"] == 1
    assert scores["overall_metrics"] is None


def test_backtest_skips_missing_lag_on_later_horizon():
    daily = history()
    daily.iloc[11] = np.nan
    predictions, scores = backtest_forecasts(IncrementModel(), daily, daily.index[40], daily.index[46])
    assert predictions.empty
    assert scores["skipped_origins"] == 1


def test_model_metadata_is_checked_before_loading(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"feature_columns": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="features or target"):
        load_forecast_model(tmp_path)
