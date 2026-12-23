"""Small synthetic tests for minute-to-day conversion."""

import pandas as pd
import pytest

from src.data_loader import MEASUREMENT_COLUMNS
from src.preprocessing import aggregate_daily, clean_readings


def make_raw(timestamps, power):
    frame = pd.DataFrame({"Date": timestamps.strftime("%d/%m/%Y"),
                          "Time": timestamps.strftime("%H:%M:%S")})
    for column in MEASUREMENT_COLUMNS:
        frame[column] = 1.0
    frame["Global_active_power"] = power
    return frame


def test_complete_day_converts_kw_to_kwh():
    times = pd.date_range("2020-01-01", periods=1440, freq="min")
    cleaned = clean_readings(make_raw(times[::-1], 2.0))
    daily = aggregate_daily(cleaned)
    assert cleaned.index.is_monotonic_increasing
    assert daily.iloc[0]["energy_kwh"] == pytest.approx(48.0)
    assert daily.iloc[0]["valid_minutes"] == 1440
    assert daily.iloc[0]["coverage_fraction"] == 1


def test_incomplete_day_has_no_training_target():
    times = pd.date_range("2020-01-01", periods=3, freq="min")
    cleaned = clean_readings(make_raw(times, [2, "?", -1]))
    daily = aggregate_daily(cleaned)
    assert pd.isna(daily.iloc[0]["energy_kwh"])
    assert daily.iloc[0]["observed_energy_kwh"] == pytest.approx(2 / 60)
    assert daily.iloc[0]["valid_minutes"] == 1


def test_duplicate_timestamps_are_rejected():
    times = pd.DatetimeIndex(["2020-01-01", "2020-01-01"])
    with pytest.raises(ValueError, match="Duplicate"):
        clean_readings(make_raw(times, 1))


def test_invalid_timestamp_is_rejected():
    raw = make_raw(pd.date_range("2020-01-01", periods=1), 1)
    raw.loc[0, "Date"] = "invalid"
    with pytest.raises(ValueError, match="timestamps"):
        clean_readings(raw)


def test_missing_entire_day_is_preserved():
    times = pd.DatetimeIndex(["2020-01-01", "2020-01-03"])
    daily = aggregate_daily(clean_readings(make_raw(times, [1, 1])))
    assert len(daily) == 3
    assert daily.iloc[1]["valid_minutes"] == 0
    assert pd.isna(daily.iloc[1]["observed_energy_kwh"])
