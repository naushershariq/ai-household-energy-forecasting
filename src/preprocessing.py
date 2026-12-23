"""Clean minute readings and aggregate them into daily energy."""

import pandas as pd

from .data_loader import MEASUREMENT_COLUMNS

MINUTES_PER_DAY = 24 * 60


def clean_readings(raw: pd.DataFrame) -> pd.DataFrame:
    """Return chronologically ordered readings indexed by unique minute timestamps."""
    required = {"Date", "Time", *MEASUREMENT_COLUMNS}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    timestamps = pd.to_datetime(
        raw["Date"].astype(str) + " " + raw["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S", errors="coerce",
    )
    if timestamps.isna().any() or (timestamps.dt.second != 0).any():
        raise ValueError("All timestamps must be valid and aligned to whole minutes.")
    if timestamps.duplicated().any():
        raise ValueError("Duplicate timestamps would double-count energy.")
    cleaned = raw.loc[:, list(MEASUREMENT_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.replace([float("inf"), float("-inf")], float("nan"))
    # Negative active power is treated as invalid for this consumption-only target.
    cleaned.loc[cleaned["Global_active_power"] < 0, "Global_active_power"] = float("nan")
    cleaned.index = pd.DatetimeIndex(timestamps, name="timestamp")
    return cleaned.sort_index()


def aggregate_daily(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Sum observed minute energy and expose targets only for complete days."""
    if not isinstance(cleaned.index, pd.DatetimeIndex) or cleaned.empty:
        raise ValueError("A nonempty DatetimeIndex is required.")
    if cleaned.index.has_duplicates or not cleaned.index.equals(cleaned.index.floor("min")):
        raise ValueError("Timestamps must be unique and aligned to whole minutes.")
    power = cleaned["Global_active_power"].sort_index()
    valid_minutes = power.resample("D").count()
    # Each reading is the mean kW over one minute, so divide the sum by 60.
    observed = power.resample("D").sum(min_count=1) / 60
    daily = pd.DataFrame({
        "energy_kwh": observed.where(valid_minutes == MINUTES_PER_DAY),
        "observed_energy_kwh": observed,
        "valid_minutes": valid_minutes,
        "coverage_fraction": valid_minutes / MINUTES_PER_DAY,
    })
    daily.index.name = "date"
    return daily
