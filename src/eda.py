"""Descriptive analysis and charts for complete daily energy readings."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_daily_energy(path: Path) -> pd.Series:
    """Load daily targets, preserving missing dates as gaps."""
    frame = pd.read_csv(path)
    if not {"date", "energy_kwh"}.issubset(frame.columns) or frame.empty:
        raise ValueError("Expected a nonempty CSV with date and energy_kwh columns.")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Dates must be present and unique.")
    energy = pd.to_numeric(frame["energy_kwh"], errors="raise")
    valid = energy.dropna()
    if valid.empty or not np.isfinite(valid).all() or (valid < 0).any():
        raise ValueError("Energy must contain finite, nonnegative values.")
    series = pd.Series(energy.to_numpy(), index=pd.DatetimeIndex(dates), name="energy_kwh")
    series = series.sort_index().asfreq("D")
    series.index.name = "date"
    return series


def monthly_summary(daily: pd.Series) -> pd.DataFrame:
    """Summarize observed complete days and calendar-month coverage."""
    totals = daily.resample("MS").sum(min_count=1)
    counts = daily.resample("MS").count()
    return pd.DataFrame({
        "energy_kwh": totals,
        "complete_days": counts,
        "coverage": counts / totals.index.days_in_month,
    })


def weekday_summary(daily: pd.Series) -> pd.Series:
    """Average daily energy by weekday, Monday through Sunday."""
    return daily.groupby(daily.index.dayofweek).mean().reindex(range(7))


def highest_days(daily: pd.Series, count: int = 10) -> pd.Series:
    """Return the largest observed daily targets in descending order."""
    if count < 1:
        raise ValueError("count must be positive.")
    return daily.dropna().sort_values(ascending=False, kind="stable").head(count)


def generate_eda(daily: pd.Series, output_dir: Path) -> dict:
    """Save six descriptive charts and a JSON summary."""
    if daily.empty or daily.notna().sum() == 0:
        raise ValueError("At least one complete day is required.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, filename):
        try:
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily, color="#176b87", linewidth=0.8)
    ax.set(title="Daily household energy", xlabel="Date", ylabel="Energy (kWh)")
    save(fig, "01_daily.png")

    monthly = monthly_summary(daily)
    fig, (ax, coverage_ax) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
    ax.bar(monthly.index, monthly["energy_kwh"], width=23, color="#176b87")
    ax.set(title="Monthly energy from complete days", ylabel="Observed energy (kWh)")
    coverage_ax.plot(monthly.index, monthly["coverage"], color="#b45309")
    coverage_ax.set(xlabel="Month", ylabel="Coverage", ylim=(0, 1.05))
    save(fig, "02_monthly.png")

    weekdays = weekday_summary(daily)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], weekdays, color="#176b87")
    ax.set(title="Average daily energy by weekday", xlabel="Weekday", ylabel="Mean energy (kWh)")
    save(fig, "03_weekday.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(daily.dropna(), bins=30, color="#176b87", edgecolor="white")
    ax.set(title="Distribution of daily energy", xlabel="Daily energy (kWh)", ylabel="Number of days")
    save(fig, "04_distribution.png")

    peaks = highest_days(daily)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(peaks.index.strftime("%Y-%m-%d"), peaks, color="#b45309")
    ax.set(title="Highest observed daily energy", xlabel="Date", ylabel="Energy (kWh)")
    ax.tick_params(axis="x", labelrotation=45)
    save(fig, "05_high_days.png")

    fig, ax = plt.subplots(figsize=(12, 4))
    trend = daily.rolling(30, min_periods=24).mean()
    ax.plot(trend.index, trend, color="#176b87", linewidth=1.5)
    ax.set(title="Long-term trend — trailing 30-day mean", xlabel="Date", ylabel="Mean energy (kWh)")
    save(fig, "06_trend.png")

    summary = {
        "first_date": daily.index.min().date().isoformat(),
        "last_date": daily.index.max().date().isoformat(),
        "complete_days": int(daily.count()),
        "missing_days": int(daily.isna().sum()),
        "total_complete_day_energy_kwh": float(daily.sum()),
        "mean_daily_energy_kwh": float(daily.mean()),
        "highest_day": peaks.index[0].date().isoformat(),
        "highest_day_energy_kwh": float(peaks.iloc[0]),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
