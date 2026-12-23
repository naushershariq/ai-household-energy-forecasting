"""Verify calendar alignment and absence of target leakage."""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    FEATURE_COLUMNS, build_features, features_for_next_day, prepare_supervised,
)


def sample_daily():
    return pd.Series(np.arange(1, 61, dtype=float),
                     index=pd.date_range("2020-01-01", periods=60, freq="D"), name="energy_kwh")


def test_lags_and_rolling_use_only_past_values():
    daily = sample_daily()
    features = build_features(daily)
    row = features.iloc[30]
    assert tuple(features.columns) == FEATURE_COLUMNS
    assert row["lag_1"] == 30
    assert row["lag_7"] == 24
    assert row["lag_14"] == 17
    assert row["lag_30"] == 1
    assert row["rolling_mean_7"] == pytest.approx(np.mean(range(24, 31)))
    assert row["rolling_mean_30"] == pytest.approx(15.5)
    assert pd.isna(features.iloc[19]["rolling_mean_30"])


def test_current_and_future_targets_cannot_change_features():
    daily = sample_daily()
    changed = daily.copy()
    changed.iloc[30:] = 99999
    pd.testing.assert_series_equal(build_features(daily).iloc[30], build_features(changed).iloc[30])


def test_rolling_means_require_minimum_observations():
    daily = sample_daily()
    daily.iloc[:10] = np.nan
    assert pd.notna(build_features(daily).iloc[30]["rolling_mean_30"])
    daily.iloc[10] = np.nan
    assert pd.isna(build_features(daily).iloc[30]["rolling_mean_30"])
    daily = sample_daily()
    daily.iloc[23:25] = np.nan
    assert pd.notna(build_features(daily).iloc[30]["rolling_mean_7"])
    daily.iloc[25] = np.nan
    assert pd.isna(build_features(daily).iloc[30]["rolling_mean_7"])


def test_calendar_features():
    row = build_features(sample_daily()).loc["2020-01-04"]
    assert row["day_of_week"] == 5  # Monday is zero.
    assert row["day_of_month"] == 4
    assert row["month"] == 1
    assert row["is_weekend"] == 1


def test_missing_day_is_not_skipped_by_lags():
    daily = sample_daily().drop([pd.Timestamp("2020-01-15"), pd.Timestamp("2020-02-05")])
    features = build_features(daily)
    assert pd.isna(features.loc["2020-01-16", "lag_1"])
    assert features.loc["2020-02-01", "rolling_mean_30"] == pytest.approx(480 / 29)
    assert pd.isna(features.loc["2020-02-06", "lag_1"])
    assert pd.Timestamp("2020-02-06") not in prepare_supervised(daily).index


def test_next_day_matches_training_features():
    daily = sample_daily()
    date = daily.index[-1]
    next_row = features_for_next_day(daily.iloc[:-1], date)
    pd.testing.assert_frame_equal(next_row, build_features(daily).loc[[date]])
    assert len(prepare_supervised(daily)) == 30


def test_next_day_rejects_future_or_incomplete_history():
    daily = sample_daily()
    with pytest.raises(ValueError, match="immediately after"):
        features_for_next_day(daily, daily.index[-1])
    with pytest.raises(ValueError, match="history"):
        features_for_next_day(daily.iloc[-10:], daily.index[-1] + pd.offsets.Day())


def test_invalid_input_is_rejected():
    daily = sample_daily()
    daily.iloc[0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        build_features(daily)
    duplicate = pd.concat([sample_daily(), sample_daily().iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        build_features(duplicate)
