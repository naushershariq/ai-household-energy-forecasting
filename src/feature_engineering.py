"""Build calendar and past-consumption features for daily forecasting."""

import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 30)
ROLLING_WINDOWS = (7, 30)
ROLLING_MIN_OBSERVATIONS = {7: 5, 30: 20}
FEATURE_COLUMNS = (
    "day_of_week", "day_of_month", "month", "is_weekend",
    *(f"lag_{lag}" for lag in LAGS),
    *(f"rolling_mean_{window}" for window in ROLLING_WINDOWS),
)


class InsufficientHistoryError(ValueError):
    """Required historical inputs are unavailable."""


def _daily_calendar(daily: pd.Series) -> pd.Series:
    """Validate readings and insert missing calendar dates as NaN."""
    if daily.empty or not isinstance(daily.index, pd.DatetimeIndex):
        raise ValueError("A nonempty series with a DatetimeIndex is required.")
    if daily.index.tz is not None or daily.index.hasnans or daily.index.has_duplicates:
        raise ValueError("Dates must be unique, valid and timezone-naive.")
    if not daily.index.equals(daily.index.normalize()):
        raise ValueError("Dates must be at midnight for daily readings.")
    values = pd.to_numeric(daily, errors="raise").astype(float)
    valid = values.dropna()
    if not np.isfinite(valid).all() or (valid < 0).any():
        raise ValueError("Consumption must be nonnegative and finite or missing.")
    return values.sort_index().asfreq("D").rename("energy_kwh")


def build_features(daily: pd.Series) -> pd.DataFrame:
    """Build inputs for each date using consumption strictly before that date."""
    daily = _daily_calendar(daily)
    index = daily.index
    features = pd.DataFrame({
        "day_of_week": index.dayofweek,
        "day_of_month": index.day,
        "month": index.month,
        "is_weekend": (index.dayofweek >= 5).astype(int),
    }, index=index)
    for lag in LAGS:
        features[f"lag_{lag}"] = daily.shift(lag)
    past = daily.shift(1)
    for window in ROLLING_WINDOWS:
        features[f"rolling_mean_{window}"] = past.rolling(
            window, min_periods=ROLLING_MIN_OBSERVATIONS[window]
        ).mean()
    features.index.name = "date"
    return features.loc[:, list(FEATURE_COLUMNS)]


def prepare_supervised(daily: pd.Series) -> pd.DataFrame:
    """Keep rows with a known target and all required historical inputs."""
    daily = _daily_calendar(daily)
    return build_features(daily).join(daily).dropna()


def features_for_next_day(history: pd.Series, prediction_date: pd.Timestamp) -> pd.DataFrame:
    """Build one input row from history ending before the requested next day."""
    history = _daily_calendar(history)
    date = pd.Timestamp(prediction_date)
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError("Prediction date must be a timezone-naive calendar date.")
    if date != history.index[-1] + pd.offsets.Day():
        raise ValueError("Prediction date must be the day immediately after history.")
    extended = pd.concat([history, pd.Series([np.nan], index=pd.DatetimeIndex([date]))])
    row = build_features(extended).loc[[date]]
    if row.isna().any(axis=None):
        raise InsufficientHistoryError("Insufficient history for the required lags or rolling windows.")
    return row
