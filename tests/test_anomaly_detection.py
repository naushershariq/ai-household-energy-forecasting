"""Tests for past-only high-consumption detection."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.anomaly_detection import detect_high_consumption, save_anomaly_chart


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)), dtype=float)


def test_spike_is_flagged_without_using_it_in_threshold():
    daily = series(([8, 9, 10, 11, 12] * 4) + [30, 100])
    result = detect_high_consumption(daily)
    row = result.iloc[20]
    assert row.reference_kwh == 10
    assert row.threshold_kwh == pytest.approx(10 + 3 * 1.4826)
    assert row.threshold_method == "mad"
    assert row.status == "high"
    assert row.is_anomaly
    daily.iloc[20:] = 1000
    changed = detect_high_consumption(daily)
    assert changed.iloc[20].threshold_kwh == row.threshold_kwh


def test_missing_days_and_insufficient_history_are_labeled():
    daily = series(list(range(28)) + [50, np.nan])
    daily.iloc[3] = np.nan
    result = detect_high_consumption(daily)
    assert result.iloc[0].status == "insufficient_history"
    assert result.iloc[3].status == "missing"
    assert result.iloc[-1].status == "missing"
    assert result.iloc[28].history_days == 27
    assert result.iloc[28].threshold_method == "mad"
    assert pd.notna(result.iloc[28].threshold_kwh)


def test_flat_history_uses_standard_deviation_fallback():
    result = detect_high_consumption(series([10] * 20 + [10, 11]))
    assert result.iloc[20].threshold_method == "standard_deviation"
    assert result.iloc[20].threshold_kwh == 10
    assert result.iloc[20].status == "normal"
    assert result.iloc[21].status == "high"


def test_window_uses_calendar_days_and_preserves_gaps():
    daily = series([10] * 29)
    daily = daily.drop(daily.index[1:10])
    result = detect_high_consumption(daily)
    assert len(result) == 29
    assert result.iloc[1].status == "missing"
    assert result.iloc[-1].history_days == 19
    assert result.iloc[-1].status == "insufficient_history"


def test_chart_is_saved(tmp_path):
    result = detect_high_consumption(series([10] * 25 + [25]))
    path = tmp_path / "anomalies.png"
    save_anomaly_chart(result, path)
    assert path.stat().st_size > 0


def test_invalid_consumption_is_rejected():
    with pytest.raises(ValueError, match="nonnegative"):
        detect_high_consumption(series([10, -1]))
